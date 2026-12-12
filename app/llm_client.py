"""Bounded streaming transport for the Chat Completions protocol.

Only stdlib + the installed HTTPX/AnyIO. This adapter does not select a model, execute tools,
log provider bodies, or claim compatibility with Responses-only models.
The caller owns user-facing SSE, total agent budgets and tool validation.
"""
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import math
import os
import re
import time
from urllib.parse import urlsplit

import httpx
import anyio


MESSAGES = {
    "not_configured": "Задайте LLM_BASE_URL и LLM_MODEL.",
    "invalid_configuration": "Некорректная конфигурация подключения к LLM.",
    "request_limit": "Вход модели превышает установленный предел.",
    "deadline": "Истёк общий срок выполнения запроса модели.",
    "timeout": "Модель не ответила за установленное время.",
    "network": "Не удалось завершить соединение с моделью.",
    "rate_limited": "Провайдер модели ограничил частоту запросов.",
    "provider_unavailable": "Провайдер модели временно недоступен.",
    "authentication": "Провайдер модели отклонил авторизацию.",
    "provider_rejected": "Провайдер отклонил параметры запроса модели.",
    "protocol": "Модель вернула неподдерживаемый формат потока.",
    "incomplete_stream": "Поток модели оборвался до подтверждённого завершения.",
    "response_limit": "Поток модели превысил установленный размер.",
    "tool_call_limit": "Модель запросила слишком много вызовов инструментов.",
}


class LLMError(RuntimeError):
    """All public fields are safe to put in an application error/trace."""
    def __init__(self, code, *, status=None, retryable=False, partial=False,
                 attempts=0, retry_after=None, usage=None, attempt_summaries=None):
        self.code = code
        self.status = status
        self.retryable = retryable
        self.partial = partial
        self.attempts = attempts
        self.retry_after = retry_after
        self.usage = usage or unavailable_usage()
        self.attempt_summaries = list(attempt_summaries or [])
        super().__init__(MESSAGES.get(code, MESSAGES["protocol"]))


@dataclass(frozen=True)
class Settings:
    base_url: str = field(repr=False)
    model: str
    api_key: str = field(default="", repr=False)

    def __post_init__(self):
        if not self.base_url or not self.model:
            raise LLMError("not_configured")
        try:
            parsed = urlsplit(self.base_url)
            valid = (parsed.scheme in ("https", "http") and parsed.hostname
                     and parsed.username is None and parsed.password is None
                     and not parsed.query and not parsed.fragment
                     and len(self.base_url) <= 2048 and len(self.model) <= 256
                     and not any(ord(char) < 32 for char in self.base_url + self.model + self.api_key))
            parsed.port
        except (ValueError, TypeError):
            valid = False
        if not valid:
            raise LLMError("invalid_configuration")

    @property
    def endpoint(self):
        return self.base_url.rstrip("/") + "/chat/completions"


def settings_from_env():
    return Settings(
        base_url=os.environ.get("LLM_BASE_URL", "").strip(),
        model=os.environ.get("LLM_MODEL", "").strip(),
        api_key=os.environ.get("LLM_API_KEY", "").strip(),
    )


def configuration_status():
    """Configuration presence is not provider availability or a paid probe."""
    try:
        config = settings_from_env()
    except LLMError as error:
        return {"status": error.code, "protocol": "chat_completions", "availability": "not_checked"}
    return {"status": "configured", "model": config.model,
            "protocol": "chat_completions", "api_key_present": bool(config.api_key),
            "availability": "not_checked"}


def unavailable_usage(reason="provider_did_not_report"):
    return {"input_tokens": None, "output_tokens": None, "total_tokens": None,
            "cached_input_tokens": None, "reasoning_output_tokens": None,
            "source": "unavailable", "reason": reason}


def parse_usage(value):
    if value is None:
        return None
    if not isinstance(value, dict):
        return unavailable_usage("invalid_provider_usage")
    result = unavailable_usage()
    for source, target in (("prompt_tokens", "input_tokens"),
                           ("completion_tokens", "output_tokens"),
                           ("total_tokens", "total_tokens")):
        number = value.get(source)
        if number is not None and (type(number) is not int or number < 0):
            return unavailable_usage("invalid_provider_usage")
        result[target] = number
    for detail_name, source, target in (
        ("prompt_tokens_details", "cached_tokens", "cached_input_tokens"),
        ("completion_tokens_details", "reasoning_tokens", "reasoning_output_tokens"),
    ):
        detail = value.get(detail_name)
        if isinstance(detail, dict) and type(detail.get(source)) is int and detail[source] >= 0:
            result[target] = detail[source]
    if result["input_tokens"] is not None and result["output_tokens"] is not None:
        result["source"] = "provider"
        result["reason"] = None
    return result


def _retry_after(value):
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            stamp = parsedate_to_datetime(value)
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            seconds = (stamp - datetime.now(timezone.utc)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return None
    return max(0.0, seconds) if math.isfinite(seconds) else None


def _http_error(response):
    code = response.status_code
    retry_after = _retry_after(response.headers.get("Retry-After"))
    if code == 429:
        return LLMError("rate_limited", status=code, retryable=True, retry_after=retry_after)
    if 500 <= code <= 599:
        return LLMError("provider_unavailable", status=code, retryable=True, retry_after=retry_after)
    if code in (401, 403):
        return LLMError("authentication", status=code)
    return LLMError("provider_rejected", status=code)


async def _before_deadline(awaitable, deadline, timeout=None):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        # Close a not-yet-awaited coroutine instead of leaking a warning/task.
        if hasattr(awaitable, "close"):
            awaitable.close()
        raise LLMError("deadline")
    try:
        return await asyncio.wait_for(awaitable, timeout=min(remaining, timeout) if timeout else remaining)
    except TimeoutError:
        if time.monotonic() >= deadline:
            raise LLMError("deadline") from None
        raise LLMError("timeout", retryable=True) from None


async def _close_shielded(awaitable):
    """Allow socket cleanup under AnyIO level cancellation, with bounded grace."""
    with anyio.move_on_after(2, shield=True):
        try:
            await awaitable
        except (httpx.HTTPError, OSError):
            # Cleanup must not replace the safe original request error.
            pass


async def _sse_data(response, *, deadline, read_timeout, max_event_bytes, byte_budget):
    """Parse SSE without unbounded aiter_lines buffering; UTF-8 may span chunks."""
    buffer = b""
    data_lines = []
    event_bytes = 0
    # Do not set chunk_size: HTTPX would coalesce token-sized network chunks
    # until that many bytes arrive, delaying actual streaming and TTFT.
    iterator = response.aiter_bytes().__aiter__()
    while True:
        try:
            block = await _before_deadline(iterator.__anext__(), deadline, read_timeout)
        except StopAsyncIteration:
            if buffer:
                block, buffer = buffer + b"\n\n", b""
                eof = True
            elif data_lines:
                yield b"\n".join(data_lines)
                return
            else:
                return
        else:
            eof = False
            byte_budget["received"] += len(block)
            if byte_budget["received"] > byte_budget["maximum"]:
                raise LLMError("response_limit")
        buffer += block
        while b"\n" in buffer:
            raw_line, buffer = buffer.split(b"\n", 1)
            event_bytes += len(raw_line) + 1
            if event_bytes > max_event_bytes:
                raise LLMError("response_limit")
            line = raw_line.removesuffix(b"\r")
            if not line:
                if data_lines:
                    yield b"\n".join(data_lines)
                data_lines, event_bytes = [], 0
            elif line.startswith(b"data:"):
                value = line[5:]
                data_lines.append(value[1:] if value.startswith(b" ") else value)
            # Comments and event/id/retry fields are metadata, not answer text.
        if len(buffer) + event_bytes > max_event_bytes:
            raise LLMError("response_limit")
        if eof:
            return


def _bad_constant(_):
    raise ValueError("Non-finite JSON number")


def _consume_chunk(raw, state, *, max_tool_calls, max_tool_arguments_bytes):
    try:
        chunk = json.loads(raw.decode("utf-8"), parse_constant=_bad_constant)
    except (UnicodeError, ValueError, RecursionError):
        raise LLMError("protocol") from None
    if not isinstance(chunk, dict) or chunk.get("error") is not None:
        raise LLMError("protocol")
    if state["first_event_seconds"] is None:
        state["first_event_seconds"] = time.monotonic() - state["started"]
    returned_model = chunk.get("model")
    if returned_model is not None:
        if not isinstance(returned_model, str) or not returned_model or len(returned_model) > 256:
            raise LLMError("protocol")
        state["model"] = returned_model
    usage = parse_usage(chunk.get("usage"))
    if usage is not None:
        state["usage"] = usage
    choices = chunk.get("choices")
    if not isinstance(choices, list) or len(choices) > 1:
        raise LLMError("protocol")
    if not choices:
        return []
    choice = choices[0]
    if not isinstance(choice, dict) or choice.get("index", 0) != 0:
        raise LLMError("protocol")
    delta = choice.get("delta", {})
    if not isinstance(delta, dict):
        raise LLMError("protocol")
    texts = []
    for field_name in ("content", "refusal"):
        value = delta.get(field_name)
        if value is not None and not isinstance(value, str):
            raise LLMError("protocol")
        if value:
            if state["finish_reason"] is not None:
                raise LLMError("protocol")
            state["partial"] = True
            elapsed = time.monotonic() - state["started"]
            if state["ttft_seconds"] is None:
                state["ttft_seconds"] = elapsed
            if state["text_ttft_seconds"] is None:
                state["text_ttft_seconds"] = elapsed
            state["text"].append(value)
            state["refusal"] = state["refusal"] or field_name == "refusal"
            texts.append(value)
    calls = delta.get("tool_calls")
    if calls is not None:
        if not isinstance(calls, list):
            raise LLMError("protocol")
        for fragment in calls:
            if not isinstance(fragment, dict):
                raise LLMError("protocol")
            index = fragment.get("index")
            if type(index) is not int or not 0 <= index < max_tool_calls:
                raise LLMError("tool_call_limit")
            if state["finish_reason"] is not None:
                raise LLMError("protocol")
            state["partial"] = True
            call = state["tool_calls"].setdefault(index, {"id": None, "type": "function", "function": {"name": None, "arguments": ""}})
            identifier = fragment.get("id")
            if identifier is not None:
                if not isinstance(identifier, str) or not identifier or len(identifier) > 256:
                    raise LLMError("protocol")
                if call["id"] is not None and identifier != call["id"]:
                    raise LLMError("protocol")
                call["id"] = identifier
            if fragment.get("type") not in (None, "function"):
                raise LLMError("protocol")
            function = fragment.get("function")
            if function is not None:
                if not isinstance(function, dict):
                    raise LLMError("protocol")
                name = function.get("name")
                if name is not None:
                    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", name):
                        raise LLMError("protocol")
                    if call["function"]["name"] is not None and name != call["function"]["name"]:
                        raise LLMError("protocol")
                    call["function"]["name"] = name
                arguments = function.get("arguments")
                if arguments is not None:
                    if not isinstance(arguments, str):
                        raise LLMError("protocol")
                    call["function"]["arguments"] += arguments
                    if len(call["function"]["arguments"].encode("utf-8")) > max_tool_arguments_bytes:
                        raise LLMError("response_limit")
                if (name or arguments) and state["ttft_seconds"] is None:
                    state["ttft_seconds"] = time.monotonic() - state["started"]
    finish = choice.get("finish_reason")
    if finish is not None:
        if not isinstance(finish, str) or len(finish) > 64 or state["finish_reason"] is not None:
            raise LLMError("protocol")
        state["finish_reason"] = finish
    return texts


async def stream_chat(settings, messages, tools, *, deadline, max_output_tokens=512,
                      temperature=0.2, max_attempts=2, max_event_bytes=65536,
                      max_response_bytes=1048576, max_request_bytes=131072,
                      max_tool_calls=8, max_tool_arguments_bytes=16384,
                      read_timeout=30.0, connect_timeout=10.0,
                      max_retry_delay_seconds=10.0,
                      output_token_parameter="max_tokens", include_usage=True,
                      tool_choice="auto", parallel_tool_calls=False,
                      client=None):
    """Yield attempt/retry/text/done events for one logical LLM round.

    `deadline` is an absolute time.monotonic() deadline shared with the agent.
    `done.ttft_seconds` is the first nonempty text/refusal/function name or args;
    `done.text_ttft_seconds` is the first nonempty text/refusal specifically.
    `done.first_event_seconds` includes initial metadata-only chunks.
    A supplied AsyncClient is not closed; each response has a shielded close
    attempt with at most two seconds of cleanup grace.
    Closing HTTP does not guarantee that a remote provider stops computation.
    """
    if not isinstance(settings, Settings):
        raise LLMError("invalid_configuration")
    if (type(max_attempts) is not int or not 1 <= max_attempts <= 3
            or type(max_output_tokens) is not int or not 1 <= max_output_tokens <= 8192
            or output_token_parameter not in ("max_tokens", "max_completion_tokens")
            or not isinstance(messages, list) or not isinstance(tools, list)
            or not 1 <= max_tool_calls <= 32
            or not 1024 <= max_event_bytes <= 1048576
            or not max_event_bytes <= max_response_bytes <= 8388608
            or not 1024 <= max_request_bytes <= 1048576
            or not math.isfinite(deadline)):
        raise LLMError("invalid_configuration")
    body = {"model": settings.model, "messages": messages, "stream": True,
            "n": 1, output_token_parameter: max_output_tokens}
    if temperature is not None:
        if not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise LLMError("invalid_configuration")
        body["temperature"] = temperature
    if include_usage:
        body["stream_options"] = {"include_usage": True}
    if tools:
        body["tools"] = tools
        if tool_choice not in (None, "auto", "required", "none"):
            raise LLMError("invalid_configuration")
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        if parallel_tool_calls is not None:
            body["parallel_tool_calls"] = bool(parallel_tool_calls)
    try:
        encoded = json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (ValueError, TypeError, RecursionError):
        raise LLMError("invalid_configuration") from None
    if len(encoded) > max_request_bytes:
        raise LLMError("request_limit")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream", "Accept-Encoding": "identity"}
    if settings.api_key:
        headers["Authorization"] = "Bearer " + settings.api_key
    owned_client = client is None
    client = client or httpx.AsyncClient(trust_env=True, follow_redirects=False)
    started = time.monotonic()
    summaries = []
    byte_budget = {"received": 0, "maximum": max_response_bytes}
    try:
        for attempt in range(1, max_attempts + 1):
            if time.monotonic() >= deadline:
                raise LLMError("deadline", attempts=attempt-1, attempt_summaries=summaries)
            state = {"started": time.monotonic(), "model": settings.model,
                     "partial": False, "text": [], "tool_calls": {}, "finish_reason": None,
                     "usage": unavailable_usage(), "refusal": False,
                     "ttft_seconds": None, "text_ttft_seconds": None, "first_event_seconds": None}
            yield {"type": "attempt", "attempt": attempt, "model": settings.model}
            context = None
            response = None
            error = None
            try:
                remaining = deadline - time.monotonic()
                timeout = httpx.Timeout(min(read_timeout, max(0.001, remaining)),
                                        connect=min(connect_timeout, max(0.001, remaining)))
                context = client.stream("POST", settings.endpoint, content=encoded, headers=headers,
                                        timeout=timeout, follow_redirects=False)
                response = await _before_deadline(context.__aenter__(), deadline)
                if response.status_code != 200:
                    raise _http_error(response)
                if not response.headers.get("Content-Type", "").lower().startswith("text/event-stream"):
                    raise LLMError("protocol")
                done = False
                async for data in _sse_data(response, deadline=deadline, read_timeout=read_timeout,
                                            max_event_bytes=max_event_bytes, byte_budget=byte_budget):
                    if data.strip() == b"[DONE]":
                        done = True
                        break
                    for text in _consume_chunk(data, state, max_tool_calls=max_tool_calls,
                                               max_tool_arguments_bytes=max_tool_arguments_bytes):
                        yield {"type": "text", "text": text, "attempt": attempt}
                if not done or state["finish_reason"] is None:
                    raise LLMError("incomplete_stream", retryable=True)
                calls = [state["tool_calls"][key] for key in sorted(state["tool_calls"])]
                if state["finish_reason"] == "tool_calls":
                    identifiers = [call["id"] for call in calls]
                    if (not calls or any(not call["id"] or not call["function"]["name"] for call in calls)
                            or len(set(identifiers)) != len(identifiers)):
                        raise LLMError("protocol")
                elif calls and state["finish_reason"] == "stop":
                    raise LLMError("protocol")
            except LLMError as caught:
                error = caught
            except httpx.TimeoutException:
                error = LLMError("timeout", retryable=True)
            except httpx.RequestError:
                error = LLMError("network", retryable=True)
            finally:
                if context is not None and response is not None:
                    await _close_shielded(context.__aexit__(None, None, None))
            duration = time.monotonic() - state["started"]
            summary = {"attempt": attempt, "elapsed_seconds": duration,
                       "ttft_seconds": state["ttft_seconds"],
                       "text_ttft_seconds": state["text_ttft_seconds"],
                       "first_event_seconds": state["first_event_seconds"], "usage": state["usage"],
                       "status": error.code if error else "completed"}
            summaries.append(summary)
            if error is None:
                completed = state["finish_reason"] in ("stop", "tool_calls")
                yield {"type": "done", "model": state["model"], "requested_model": settings.model,
                       "text": "".join(state["text"]), "tool_calls": calls if completed else [],
                       "incomplete_tool_calls_count": len(calls) if not completed else 0,
                       "finish_reason": state["finish_reason"], "completed": completed,
                       "refusal": state["refusal"], "usage": state["usage"],
                       "attempt_count": attempt, "attempt_summaries": summaries,
                       "elapsed_seconds": time.monotonic() - started,
                       "ttft_seconds": state["ttft_seconds"],
                       "text_ttft_seconds": state["text_ttft_seconds"],
                       "first_event_seconds": state["first_event_seconds"]}
                return
            error.partial = state["partial"]
            if state["partial"]:
                error.retryable = False
            error.attempts = attempt
            error.usage = state["usage"]
            error.attempt_summaries = list(summaries)
            delay = max(0.25 * 2 ** (attempt - 1), error.retry_after or 0.0)
            retry = (error.retryable and not state["partial"] and attempt < max_attempts
                     and delay <= max_retry_delay_seconds and time.monotonic() + delay < deadline)
            if not retry:
                raise error from None
            yield {"type": "retry", "attempt": attempt, "reason": error.code,
                   "delay_seconds": delay, "status": error.status}
            await _before_deadline(asyncio.sleep(delay), deadline)
    finally:
        if owned_client:
            await _close_shielded(client.aclose())
