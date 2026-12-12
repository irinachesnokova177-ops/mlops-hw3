"""Native local Ollama /api/chat transport with the agent's normalized events.

No SDK, API key, cloud fallback, token-price assumption or model default.
The caller budgets context, parallelism, all LLM rounds and tool execution.
Protocol: https://docs.ollama.com/api/chat and capabilities/tool-calling.
"""
import asyncio
import json
import math
import os
import re
import time
from uuid import uuid4

import httpx

from app.llm_client import (
    LLMError,
    Settings as CompatibleSettings,
    _bad_constant,
    _before_deadline,
    _close_shielded,
    _http_error,
    unavailable_usage,
)


class Settings(CompatibleSettings):
    @property
    def endpoint(self):
        return self.base_url.rstrip("/") + "/api/chat"


def settings_from_env():
    # Deliberately do not read or forward LLM_API_KEY for the local profile.
    return Settings(os.environ.get("LLM_BASE_URL", "").strip(),
                    os.environ.get("LLM_MODEL", "").strip())


def configuration_status():
    try:
        settings = settings_from_env()
    except LLMError as error:
        return {"status": error.code, "protocol": "ollama_native", "availability": "not_checked"}
    return {"status": "configured", "model": settings.model,
            "protocol": "ollama_native", "api_key_present": False,
            "availability": "not_checked"}


def _json(value):
    try:
        result = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        result.encode("utf-8")
        return result
    except (ValueError, TypeError, RecursionError, UnicodeError):
        raise LLMError("protocol") from None


def _function_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", name):
        raise LLMError("protocol")
    return name


def native_messages(messages):
    """Translate normalized history, preserving a tool result's matching name.

    Native arguments are objects, whereas the shared agent uses a JSON string.
    Generated IDs keep separate rounds distinct even when Ollama omits IDs.
    """
    converted, call_names = [], {}
    for message in messages:
        if not isinstance(message, dict):
            raise LLMError("protocol")
        role = message.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            raise LLMError("protocol")
        content = message.get("content")
        if content is None and role == "assistant":
            content = ""
        if not isinstance(content, str):
            raise LLMError("protocol")
        native = {"role": role, "content": content}
        calls = message.get("tool_calls")
        if calls:
            if role != "assistant" or not isinstance(calls, list):
                raise LLMError("protocol")
            native["tool_calls"] = []
            for index, call in enumerate(calls):
                if not isinstance(call, dict) or call.get("type", "function") != "function":
                    raise LLMError("protocol")
                function = call.get("function")
                if not isinstance(function, dict):
                    raise LLMError("protocol")
                name = _function_name(function.get("name"))
                args = function.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args, parse_constant=_bad_constant)
                    except (ValueError, RecursionError):
                        raise LLMError("protocol") from None
                if not isinstance(args, dict):
                    raise LLMError("protocol")
                converted_call = {"function": {"index": index, "name": name, "arguments": args}}
                identifier = call.get("id")
                if identifier is not None:
                    if not isinstance(identifier, str) or not identifier or len(identifier) > 256 or identifier in call_names:
                        raise LLMError("protocol")
                    call_names[identifier] = name
                    converted_call["id"] = identifier
                native["tool_calls"].append(converted_call)
        if role == "tool":
            identifier = message.get("tool_call_id")
            name = call_names.get(identifier) if isinstance(identifier, str) else None
            if name is None:
                name = message.get("tool_name") or message.get("name")
            native["tool_name"] = _function_name(name)
            if identifier is not None:
                if identifier not in call_names:
                    raise LLMError("protocol")
                native["tool_call_id"] = identifier
        converted.append(native)
    return converted


async def _ndjson(response, *, deadline, read_timeout, max_event_bytes, byte_budget):
    # No chunk_size: coalescing tiny chunks would hide real streaming/TTFT.
    iterator = response.aiter_bytes().__aiter__()
    buffer = b""
    while True:
        try:
            block = await _before_deadline(iterator.__anext__(), deadline, read_timeout)
        except StopAsyncIteration:
            if buffer.strip():
                yield buffer
            return
        byte_budget["received"] += len(block)
        if byte_budget["received"] > byte_budget["maximum"]:
            raise LLMError("response_limit")
        buffer += block
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            if len(line) > max_event_bytes:
                raise LLMError("response_limit")
            if line.strip():
                yield line
        if len(buffer) > max_event_bytes:
            raise LLMError("response_limit")


def _usage(chunk):
    result = unavailable_usage()
    for source, target in (("prompt_eval_count", "input_tokens"),
                           ("eval_count", "output_tokens"),
                           ("prompt_eval_cached_count", "cached_input_tokens")):
        value = chunk.get(source)
        if value is not None and (type(value) is not int or value < 0):
            return unavailable_usage("invalid_provider_usage")
        result[target] = value
    if result["input_tokens"] is not None and result["output_tokens"] is not None:
        result.update(source="provider", reason=None,
                      total_tokens=result["input_tokens"] + result["output_tokens"])
    return result


def _metrics(chunk):
    result = {}
    for name in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration"):
        value = chunk.get(name)
        if type(value) is int and value >= 0:
            result[name + "_ns"] = value
    return result


def _consume(raw, state, *, max_tool_calls, max_tool_arguments_bytes):
    try:
        chunk = json.loads(raw.decode("utf-8"), parse_constant=_bad_constant)
    except (UnicodeError, ValueError, RecursionError):
        raise LLMError("protocol") from None
    if not isinstance(chunk, dict):
        raise LLMError("protocol")
    if chunk.get("error") is not None:
        # Native streaming errors arrive with HTTP 200; never echo their body.
        status = chunk.get("status")
        if type(status) is int and 400 <= status <= 599:
            raise _http_error(httpx.Response(status))
        raise LLMError("provider_unavailable", retryable=True)
    elapsed = time.monotonic() - state["started"]
    if state["first_event_seconds"] is None:
        state["first_event_seconds"] = elapsed
    model = chunk.get("model")
    if model is not None:
        if not isinstance(model, str) or not model or len(model) > 256:
            raise LLMError("protocol")
        state["model"] = model
    message = chunk.get("message", {})
    if not isinstance(message, dict) or message.get("role", "assistant") != "assistant":
        raise LLMError("protocol")
    content = message.get("content", "")
    thinking = message.get("thinking", "")
    if not isinstance(content, str) or not isinstance(thinking, str):
        raise LLMError("protocol")
    # Never surface or persist a model's reasoning text. If a selected model
    # ignores think:false, still observe its first fragment and stop retries.
    if content or thinking:
        state["partial"] = True
        if state["ttft_seconds"] is None:
            state["ttft_seconds"] = elapsed
    if thinking:
        state["thinking_observed"] = True
    if content:
        state["text"].append(content)
        if state["text_ttft_seconds"] is None:
            state["text_ttft_seconds"] = elapsed
    calls = message.get("tool_calls")
    if calls is None:
        calls = []
    if not isinstance(calls, list):
        raise LLMError("protocol")
    for call in calls:
        if len(state["tool_calls"]) >= max_tool_calls:
            raise LLMError("tool_call_limit")
        state["partial"] = True
        if state["ttft_seconds"] is None:
            state["ttft_seconds"] = elapsed
        if not isinstance(call, dict) or call.get("type", "function") != "function":
            raise LLMError("protocol")
        function = call.get("function")
        if not isinstance(function, dict) or not isinstance(function.get("arguments"), dict):
            raise LLMError("protocol")
        name = _function_name(function.get("name"))
        args = _json(function["arguments"])
        if len(args.encode("utf-8")) > max_tool_arguments_bytes:
            raise LLMError("response_limit")
        identifier = call.get("id") or f"ollama_{state['call_prefix']}_{len(state['tool_calls'])}"
        if not isinstance(identifier, str) or len(identifier) > 256 or identifier in state["call_ids"]:
            raise LLMError("protocol")
        state["call_ids"].add(identifier)
        state["tool_calls"].append({"id": identifier, "type": "function",
                                    "function": {"name": name, "arguments": args}})
    done = chunk.get("done")
    if type(done) is not bool:
        raise LLMError("protocol")
    if done:
        reason = chunk.get("done_reason")
        if not isinstance(reason, str) or not reason or len(reason) > 64:
            raise LLMError("protocol")
        state["done_reason"] = reason
        state["usage"] = _usage(chunk)
        state["provider_metrics"] = _metrics(chunk)
    return content, done


async def stream_chat(settings, messages, tools, *, deadline, max_output_tokens=512,
                      temperature=0.2, max_attempts=2, max_event_bytes=65536,
                      max_response_bytes=1048576, max_request_bytes=131072,
                      max_tool_calls=8, max_tool_arguments_bytes=16384,
                      read_timeout=60.0, connect_timeout=5.0,
                      max_retry_delay_seconds=10.0, num_ctx=8192, seed=42,
                      keep_alive="5m", client=None, response_schema=None):
    """Yield attempt/retry/text/done; tools/history use the shared agent schema.

    The local model receives think:false, num_predict and num_ctx explicitly.
    Ollama's final done_reason=stop becomes tool_calls when native calls exist.
    All other done reasons remain incomplete, and no partial call is executable.
    Closing the local connection is not a guarantee of stopping the runner.
    """
    if (not isinstance(settings, Settings) or not isinstance(messages, list) or not isinstance(tools, list)
            or type(max_attempts) is not int or not 1 <= max_attempts <= 3
            or type(max_output_tokens) is not int or not 1 <= max_output_tokens <= 8192
            or type(num_ctx) is not int or not 1024 <= num_ctx <= 131072
            or max_output_tokens >= num_ctx
            or type(seed) is not int or not 0 <= seed < 2**31
            or not isinstance(keep_alive, str) or not re.fullmatch(r"[0-9]{1,3}[sm]", keep_alive)
            or type(max_tool_calls) is not int or not 1 <= max_tool_calls <= 32
            or not 1024 <= max_event_bytes <= 1048576
            or not max_event_bytes <= max_response_bytes <= 8388608
            or not 1024 <= max_request_bytes <= 1048576
            or not math.isfinite(deadline)):
        raise LLMError("invalid_configuration")
    options = {"num_predict": max_output_tokens, "num_ctx": num_ctx, "seed": seed}
    if response_schema is not None:
        if (not isinstance(response_schema, dict) or response_schema.get("type") != "object"
                or not isinstance(response_schema.get("properties"), dict)
                or not response_schema["properties"] or tools):
            raise LLMError("invalid_configuration")
        # Keep provider grammar bounded before constructing or sending a request.
        # The application independently validates the resulting JSON semantics.
        try:
            schema_bytes = _json(response_schema).encode("utf-8")
        except LLMError:
            raise LLMError("invalid_configuration") from None
        if len(schema_bytes) > 8192:
            raise LLMError("invalid_configuration")
    if temperature is not None:
        if not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise LLMError("invalid_configuration")
        options["temperature"] = temperature
    body = {"model": settings.model, "messages": native_messages(messages), "stream": True,
            "think": False, "options": options, "keep_alive": keep_alive,
            "truncate": False, "shift": False}
    if tools:
        body["tools"] = tools
    if response_schema is not None:
        body["format"] = response_schema
    encoded = _json(body).encode("utf-8")
    if len(encoded) > max_request_bytes:
        raise LLMError("request_limit")
    headers = {"Content-Type": "application/json", "Accept": "application/x-ndjson", "Accept-Encoding": "identity"}
    owned_client = client is None
    client = client or httpx.AsyncClient(trust_env=False, follow_redirects=False)
    started, summaries = time.monotonic(), []
    byte_budget = {"received": 0, "maximum": max_response_bytes}
    try:
        for attempt in range(1, max_attempts + 1):
            if time.monotonic() >= deadline:
                raise LLMError("deadline", attempts=attempt-1, attempt_summaries=summaries)
            state = {"started": time.monotonic(), "model": settings.model, "partial": False,
                     "text": [], "tool_calls": [], "call_ids": set(), "call_prefix": uuid4().hex,
                     "done_reason": None, "usage": unavailable_usage(), "provider_metrics": {},
                     "thinking_observed": False, "ttft_seconds": None,
                     "text_ttft_seconds": None, "first_event_seconds": None}
            yield {"type": "attempt", "attempt": attempt, "model": settings.model}
            context, response, error = None, None, None
            try:
                remaining = deadline - time.monotonic()
                timeout = httpx.Timeout(min(read_timeout, max(0.001, remaining)),
                                        connect=min(connect_timeout, max(0.001, remaining)))
                context = client.stream("POST", settings.endpoint, content=encoded, headers=headers,
                                        timeout=timeout, follow_redirects=False)
                response = await _before_deadline(context.__aenter__(), deadline)
                if response.status_code != 200:
                    raise _http_error(response)
                content_type = response.headers.get("Content-Type", "").lower().split(";", 1)[0]
                if content_type not in ("application/x-ndjson", "application/json"):
                    raise LLMError("protocol")
                done = False
                async for data in _ndjson(response, deadline=deadline, read_timeout=read_timeout,
                                          max_event_bytes=max_event_bytes, byte_budget=byte_budget):
                    content, done = _consume(data, state, max_tool_calls=max_tool_calls,
                                             max_tool_arguments_bytes=max_tool_arguments_bytes)
                    if content:
                        yield {"type": "text", "text": content, "attempt": attempt}
                    if done:
                        break
                if not done:
                    raise LLMError("incomplete_stream", retryable=True)
            except LLMError as caught:
                error = caught
            except httpx.TimeoutException:
                error = LLMError("timeout", retryable=True)
            except httpx.RequestError:
                error = LLMError("network", retryable=True)
            finally:
                if context is not None and response is not None:
                    await _close_shielded(context.__aexit__(None, None, None))
            completed = state["done_reason"] == "stop"
            summaries.append({"attempt": attempt, "elapsed_seconds": time.monotonic() - state["started"],
                              "ttft_seconds": state["ttft_seconds"], "text_ttft_seconds": state["text_ttft_seconds"],
                              "first_event_seconds": state["first_event_seconds"], "usage": state["usage"],
                              "provider_metrics": state["provider_metrics"],
                              "status": error.code if error else ("completed" if completed else "incomplete")})
            if error is None:
                calls = state["tool_calls"]
                finish = "tool_calls" if completed and calls else state["done_reason"]
                yield {"type": "done", "model": state["model"], "requested_model": settings.model,
                       "text": "".join(state["text"]), "tool_calls": calls if completed else [],
                       "incomplete_tool_calls_count": len(calls) if not completed else 0,
                       "finish_reason": finish, "native_done_reason": state["done_reason"],
                       "completed": completed, "refusal": False, "usage": state["usage"],
                       "provider_metrics": state["provider_metrics"], "thinking_observed": state["thinking_observed"],
                       "attempt_count": attempt, "attempt_summaries": summaries,
                       "elapsed_seconds": time.monotonic() - started, "ttft_seconds": state["ttft_seconds"],
                       "text_ttft_seconds": state["text_ttft_seconds"], "first_event_seconds": state["first_event_seconds"],
                       "protocol": "ollama_native"}
                return
            error.partial = state["partial"]
            if state["partial"]:
                error.retryable = False
            error.attempts, error.usage = attempt, state["usage"]
            error.attempt_summaries = list(summaries)
            delay = max(0.25 * 2 ** (attempt-1), error.retry_after or 0.0)
            if not (error.retryable and not state["partial"] and attempt < max_attempts
                    and delay <= max_retry_delay_seconds and time.monotonic() + delay < deadline):
                raise error from None
            yield {"type": "retry", "attempt": attempt, "reason": error.code,
                   "delay_seconds": delay, "status": error.status}
            await _before_deadline(asyncio.sleep(delay), deadline)
    finally:
        if owned_client:
            await _close_shielded(client.aclose())
