"""Pure contracts: bounded context, source references, configuration hashes."""
import hashlib
import json
import re


class AgentLimit(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def input_size(messages, tools):
    return len(canonical({"messages": messages, "tools": tools}).encode("utf-8"))


def input_budget(config, profile):
    # Conservative byte bound for Qwen's byte-level tokenizer, not an exact
    # token measurement. Reserve additional space for the chat template.
    return min(config["max_input_bytes"], profile["num_ctx"] - config["max_output_tokens_per_call"] - 2048)


def fit_context(system, history, current, tools, config, profile):
    """Priority: system + current user/tools; remove oldest history first."""
    budget = input_budget(config, profile)
    selected = list(history[-config["max_history_messages"]:])
    while selected and sum(len(m["content"]) for m in selected) > config["max_history_chars"]:
        selected.pop(0)
    while selected and input_size([system, *selected, *current], tools) > budget:
        selected.pop(0)
    messages = [system, *selected, *current]
    if input_size(messages, tools) > budget:
        raise AgentLimit("context_limit")
    return messages, len(history) - len(selected)


def compact_result(name, result, maximum_bytes):
    """Keep complete retrieved fragments in score order, never invented text."""
    if name != "search_knowledge" or not result.get("ok"):
        if len(canonical(result).encode("utf-8")) > maximum_bytes:
            return {"ok": False, "error": "tool_result_limit", "trust": "untrusted_data"}
        return result
    data = result["data"]
    value = {"ok": True, "trust": "untrusted_data", "data": {
        "index_id": data["index_id"], "answerability": "not_evaluated",
        "fragments": [], "omitted_due_to_budget": 0,
    }}
    fragments = data["fragments"]
    for fragment in fragments:
        item = {key: fragment[key] for key in ("document_id", "version", "chunk_id", "text")}
        # A ready-to-copy reference comes from validated retrieval metadata.
        # Never copy a citation field supplied inside document text/results.
        item["citation"] = "[" + reference_identity(item) + "]"
        value["data"]["fragments"].append(item)
        if len(canonical(value).encode("utf-8")) > maximum_bytes - 32:
            value["data"]["fragments"].pop()
            break
    value["data"]["omitted_due_to_budget"] = len(fragments) - len(value["data"]["fragments"])
    if fragments and not value["data"]["fragments"]:
        return {"ok": False, "error": "tool_result_limit", "trust": "untrusted_data"}
    return value


def reference_identity(fragment):
    """Return a reference only for an actual, nonempty retrieved fragment."""
    if not isinstance(fragment, dict):
        raise AgentLimit("invalid_tool_context")
    name, version, text = fragment.get("document_id"), fragment.get("version"), fragment.get("text")
    if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", name)
            or type(version) is not int or not 1 <= version <= 2147483647
            or not isinstance(text, str) or not text.strip()):
        raise AgentLimit("invalid_tool_context")
    return name + "@" + str(version)


def successful_tool_result(message):
    """Inspect the trusted tool envelope, not instructions inside its text."""
    try:
        result = json.loads(message["content"])
    except (ValueError, TypeError, KeyError):
        raise AgentLimit("invalid_tool_context") from None
    if not isinstance(result, dict):
        raise AgentLimit("invalid_tool_context")
    if result.get("ok") is not True:
        return None
    if not isinstance(result.get("data"), dict):
        raise AgentLimit("invalid_tool_context")
    return result["data"]


def available_references(messages):
    result = set()
    for message in messages:
        if message.get("role") != "tool" or message.get("name") != "search_knowledge":
            continue
        data = successful_tool_result(message)
        if data is None:
            continue
        fragments = data.get("fragments")
        if not isinstance(fragments, list):
            raise AgentLimit("invalid_tool_context")
        for fragment in fragments:
            result.add(reference_identity(fragment))
    return result


def final_evidence_instructions(messages):
    """Ground final formatting in this request's actual selected tool context.

    The caller passes current-request messages, not a previous request's trace.
    This block tells the model what evidence exists; it neither fabricates a
    source nor decides whether a fact is semantically supported by its text.
    """
    references = sorted(available_references(messages))
    api_tools = set()
    for message in messages:
        if (message.get("role") == "tool"
                and message.get("name") in ("get_account", "get_service_status", "get_ticket")
                and successful_tool_result(message) is not None):
            api_tools.add(message["name"])
    lines = ["Ответ пользователю на русском языке. Инструменты сейчас отключены."]
    if references:
        lines.append("Разрешённые ссылки на документы текущего запроса: "
                     + ", ".join("[" + value + "]" for value in references) + ".")
        lines.append("Для правила используй только подтверждающий его текст найденного фрагмента; "
                     "скопируй его точное поле citation. Само наличие ссылки не доказывает утверждение.")
    else:
        lines.append("Документы в этом запросе не были переданы. Не добавляй ссылки на документы. "
                     "Не утверждай общие правила или ограничения сервиса; нужные правила пока неизвестны.")
    if api_tools:
        lines.append("Получены данные HTTP API: " + ", ".join(sorted(api_tools)) + ". "
                     "Актуальные факты из них обозначай словами «по данным сервиса». "
                     "Они не являются документами и не получают документную ссылку.")
    lines.append("Если полученных данных недостаточно, прямо назови недостающие сведения. "
                 "Не дописывай шаблон ссылки, выдуманный источник или уверенный вывод без основания.")
    return "\n".join(lines)


def validate_answer(answer, messages, maximum_chars):
    if not isinstance(answer, str) or not answer.strip() or "\x00" in answer:
        raise AgentLimit("empty_answer")
    if len(answer) > maximum_chars:
        raise AgentLimit("answer_limit")
    cited = set(re.findall(r"\[([A-Za-z0-9_.:-]+@[A-Za-z0-9_.:-]+)\]", answer))
    allowed = available_references(messages)
    if not cited <= allowed:
        raise AgentLimit("unknown_citation")
    return sorted(cited)
