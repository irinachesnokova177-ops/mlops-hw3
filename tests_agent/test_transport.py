"""Native Ollama contracts, all HTTP responses mocked; no model downloads."""
import asyncio
import json
import time
import unittest

import httpx
import anyio
from app import ollama_client as llm
from app import llm_client as compatible_llm
from unittest.mock import patch


class Stream(httpx.AsyncByteStream):
    def __init__(self, items):
        self.items, self.closed = items, False

    async def __aiter__(self):
        for item in self.items:
            if isinstance(item, BaseException):
                raise item
            if isinstance(item, asyncio.Event):
                await item.wait()
            elif isinstance(item, float):
                await asyncio.sleep(item)
            else:
                yield item

    async def aclose(self):
        self.closed = True


def chunk(content="", *, calls=None, thinking="", done=False, reason="stop", **metrics):
    message = {"role": "assistant", "content": content, "thinking": thinking}
    if calls is not None:
        message["tool_calls"] = calls
    payload = {"model": "test-local:4b", "message": message, "done": done}
    if done:
        payload["done_reason"] = reason
    return json.dumps({**payload, **metrics}, ensure_ascii=False).encode() + b"\n"


def response(items):
    return httpx.Response(200, headers={"Content-Type": "application/x-ndjson"}, stream=Stream(items))


def call(name="get_account", arguments=None, index=0):
    return {"function": {"index": index, "name": name, "arguments": arguments or {}}}


class OllamaTransportTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.settings = llm.Settings("http://host.docker.internal:11434", "test-local:4b", "never-send")
        self.messages = [{"role": "user", "content": "Вопрос"}]

    async def collect(self, client, tools=None, messages=None, **kwargs):
        kwargs.setdefault("deadline", time.monotonic()+10)
        return [event async for event in llm.stream_chat(
            self.settings, messages or self.messages, tools or [], client=client, **kwargs)]

    async def test_first_small_text_is_immediate_with_native_metrics(self):
        released = asyncio.Event()
        streamed = response([chunk(), chunk("Привет"), released, chunk("!"),
                             chunk(done=True, prompt_eval_count=20, eval_count=3,
                                   total_duration=2_000_000_000, load_duration=100_000_000,
                                   prompt_eval_duration=500_000_000, eval_duration=1_000_000_000)])
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: streamed)) as client:
            generator = llm.stream_chat(self.settings, self.messages, [], client=client, deadline=time.monotonic()+5)
            self.assertEqual((await anext(generator))["type"], "attempt")
            text = await asyncio.wait_for(anext(generator), .2)
            self.assertEqual(text["text"], "Привет")
            released.set()
            events = [event async for event in generator]
            self.assertFalse(client.is_closed)
        done = events[-1]
        self.assertTrue(done["completed"])
        self.assertEqual(done["text"], "Привет!")
        self.assertEqual(done["usage"]["total_tokens"], 23)
        self.assertEqual(done["usage"]["source"], "provider")
        self.assertEqual(done["provider_metrics"]["load_duration_ns"], 100_000_000)
        self.assertLessEqual(done["first_event_seconds"], done["text_ttft_seconds"])
        self.assertTrue(streamed.is_closed)

    async def test_tools_roundtrip_objects_to_json_string_and_matching_tool_name(self):
        raw = b"".join([chunk(calls=[call("search_knowledge", {"query": "Линукс"})]),
                        chunk(calls=[call(index=1)]), chunk(done=True)])
        requests = []
        def handler(request):
            requests.append(request)
            if len(requests) == 1:
                return response([raw[i:i+7] for i in range(0, len(raw), 7)])
            return response([chunk("Ответ", done=True)])
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            done = (await self.collect(client, tools=[{"type": "function", "function": {"name": "get_account"}}]))[-1]
            self.assertEqual(done["finish_reason"], "tool_calls")
            self.assertEqual(done["native_done_reason"], "stop")
            self.assertEqual(len(done["tool_calls"]), 2)
            calls = done["tool_calls"]
            self.assertNotEqual(calls[0]["id"], calls[1]["id"])
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"query": "Линукс"})
            messages = [*self.messages, {"role": "assistant", "content": None, "tool_calls": calls},
                        {"role": "tool", "tool_call_id": calls[0]["id"], "content": "документы"},
                        {"role": "tool", "tool_call_id": calls[1]["id"], "content": "тариф"}]
            await self.collect(client, messages=messages)
        wire = json.loads(requests[-1].content)["messages"]
        self.assertEqual(wire[1]["tool_calls"][0]["function"]["arguments"], {"query": "Линукс"})
        self.assertEqual(wire[2]["tool_name"], "search_knowledge")
        self.assertEqual(wire[3]["tool_name"], "get_account")

    async def test_native_request_has_local_limits_and_no_authorization_or_openai_fields(self):
        requests = []
        def handler(request):
            requests.append(request)
            return response([chunk("Ок", done=True)])
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await self.collect(client, num_ctx=8192, seed=42, max_output_tokens=512)
        request = requests[0]
        body = json.loads(request.content)
        self.assertEqual(str(request.url), "http://host.docker.internal:11434/api/chat")
        self.assertNotIn("authorization", request.headers)
        self.assertEqual(body["options"], {"num_ctx": 8192, "num_predict": 512, "seed": 42, "temperature": .2})
        self.assertFalse(body["think"])
        self.assertFalse(body["truncate"])
        self.assertFalse(body["shift"])
        for key in ("tools", "tool_choice", "stream_options", "parallel_tool_calls", "max_tokens"):
            self.assertNotIn(key, body)

    async def test_structured_ticket_decision_uses_native_format_with_normal_usage(self):
        schema = {"type": "object", "properties": {"operation": {"type": "string", "enum": ["review", "revise", "general"]}},
                  "required": ["operation"], "additionalProperties": False}
        requests = []
        answer = '{"operation":"review"}'
        def handler(request):
            requests.append(request)
            return response([chunk(answer[:10]), chunk(answer[10:]),
                             chunk(done=True, prompt_eval_count=19, eval_count=5)])
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await self.collect(client, response_schema=schema)
        body = json.loads(requests[0].content)
        self.assertEqual(body["format"], schema)
        self.assertTrue(body["stream"])
        self.assertNotIn("authorization", requests[0].headers)
        self.assertEqual(result[-1]["text"], answer)
        self.assertEqual(result[-1]["usage"]["total_tokens"], 24)
        self.assertTrue(result[-1]["completed"])
        self.assertEqual([event["type"] for event in result], ["attempt", "text", "text", "done"])

    async def test_structured_schema_is_bounded_before_network(self):
        def forbidden(request):
            self.fail("Invalid or oversized schema must not start HTTP")
        async with httpx.AsyncClient(transport=httpx.MockTransport(forbidden)) as client:
            for value in ("json", [], {"type": "object", "properties": []}, {"type": "object", "description": "x" * 100000}):
                with self.subTest(schema=type(value).__name__):
                    with self.assertRaises(llm.LLMError):
                        await self.collect(client, response_schema=value)
            schema = {"type": "object", "properties": {"value": {"type": "string", "description": "x" * 1600}}}
            with self.assertRaises(llm.LLMError) as caught:
                await self.collect(client, response_schema=schema, max_request_bytes=1024)
            self.assertEqual(caught.exception.code, "request_limit")

    async def test_length_never_returns_executable_call_or_completed_answer(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(
                lambda _: response([chunk(calls=[call()]), chunk(done=True, reason="length")]))) as client:
            done = (await self.collect(client))[-1]
        self.assertFalse(done["completed"])
        self.assertEqual(done["tool_calls"], [])
        self.assertEqual(done["incomplete_tool_calls_count"], 1)
        self.assertIsNone(done["usage"]["input_tokens"])
        self.assertEqual(done["usage"]["source"], "unavailable")

    async def test_retry_only_before_text_tools_or_thinking_and_never_echo_error(self):
        for first in (chunk("часть"), chunk(calls=[call()]), chunk(thinking="private reasoning")):
            requests = []
            def handler(request):
                requests.append(request)
                return response([first, b'{"error":"secret-file-server-message"}\n'])
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                with self.assertRaises(llm.LLMError) as caught:
                    await self.collect(client)
            self.assertEqual(len(requests), 1)
            self.assertTrue(caught.exception.partial)
            self.assertFalse(caught.exception.retryable)
            self.assertNotIn("secret-file", str(caught.exception))
        requests = []
        def retry_handler(request):
            requests.append(request)
            return httpx.Response(503) if len(requests) == 1 else response([chunk("Ок", done=True)])
        async with httpx.AsyncClient(transport=httpx.MockTransport(retry_handler)) as client:
            events = await self.collect(client)
        self.assertEqual([event["type"] for event in events], ["attempt", "retry", "attempt", "text", "done"])

    async def test_missing_done_and_malformed_tool_arguments_are_controlled(self):
        malformed = call()
        malformed["function"]["arguments"] = '{"query":"this is not a native object"}'
        for parts, code in (([chunk("cut off")], "incomplete_stream"),
                            ([chunk(calls=[malformed])], "protocol")):
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response(parts))) as client:
                with self.assertRaises(llm.LLMError) as caught:
                    await self.collect(client)
            self.assertEqual(caught.exception.code, code)
            self.assertTrue(caught.exception.partial)

    async def test_thinking_is_not_exposed_and_ttft_distinguishes_answer(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response([
                chunk(thinking="private chain"), .01, chunk("Ответ"), chunk(done=True)]))) as client:
            events = await self.collect(client)
        self.assertNotIn("private chain", json.dumps(events))
        done = events[-1]
        self.assertTrue(done["thinking_observed"])
        self.assertLess(done["ttft_seconds"], done["text_ttft_seconds"])

    async def test_deadline_and_cancellation_close_streams(self):
        stream = response([chunk(), 2.0])
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: stream)) as client:
            with self.assertRaises(llm.LLMError) as caught:
                await self.collect(client, deadline=time.monotonic()+.05)
            self.assertFalse(client.is_closed)
        self.assertEqual(caught.exception.code, "deadline")
        self.assertTrue(stream.is_closed)
        stream = response([chunk(), asyncio.Event()])
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: stream)) as client:
            generator = llm.stream_chat(self.settings, self.messages, [], client=client, deadline=time.monotonic()+5)
            await anext(generator)
            pending = asyncio.create_task(anext(generator))
            await asyncio.sleep(.01)
            pending.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await pending
            await generator.aclose()
            self.assertFalse(client.is_closed)
        self.assertTrue(stream.is_closed)

    async def test_byte_and_tool_count_limits_and_redirect_denial(self):
        cases = [([chunk("x"*2000)], {"max_event_bytes": 1024}, "response_limit"),
                 ([chunk(calls=[call(), call(index=1)])], {"max_tool_calls": 1}, "tool_call_limit")]
        for items, options, code in cases:
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response(items))) as client:
                with self.assertRaises(llm.LLMError) as caught:
                    await self.collect(client, **options)
            self.assertEqual(caught.exception.code, code)
        requests = []
        def redirect(request):
            requests.append(request)
            return httpx.Response(307, headers={"Location": "https://remote.invalid/cloud"})
        async with httpx.AsyncClient(transport=httpx.MockTransport(redirect), follow_redirects=True) as client:
            with self.assertRaises(llm.LLMError):
                await self.collect(client)
        self.assertEqual(len(requests), 1)

    async def test_invalid_input_cannot_start_http(self):
        def forbidden(request):
            self.fail("No HTTP request should start")
        async with httpx.AsyncClient(transport=httpx.MockTransport(forbidden)) as client:
            with self.assertRaises(llm.LLMError) as caught:
                await self.collect(client, max_request_bytes=1024, messages=[{"role": "user", "content": "x"*2000}])
            self.assertEqual(caught.exception.code, "request_limit")
            with self.assertRaises(llm.LLMError):
                await self.collect(client, messages=[{"role": "tool", "tool_call_id": "missing", "content": "bad"}])

    async def test_native_stream_error_status_is_classified_without_echoing_body(self):
        requests = []
        def handler(request):
            requests.append(request)
            return response([b'{"error":"private context limit body","status":413}\n'])
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with self.assertRaises(llm.LLMError) as caught:
                await self.collect(client)
        self.assertEqual(len(requests), 1)
        self.assertEqual(caught.exception.code, "provider_rejected")
        self.assertEqual(caught.exception.status, 413)
        self.assertNotIn("private", str(caught.exception))

    async def test_anyio_level_cancellation_shields_socket_and_owned_client_cleanup(self):
        class ClosingStream(Stream):
            async def aclose(self):
                await anyio.lowlevel.checkpoint()
                self.closed = True

        class ClosingTransport(httpx.MockTransport):
            closed = False
            async def aclose(self):
                await anyio.lowlevel.checkpoint()
                self.closed = True

        for module, wire, content_type in (
            (llm, chunk("Ответ"), "application/x-ndjson"),
            (compatible_llm, b'data: {"choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}]}\n\n', "text/event-stream"),
        ):
            with self.subTest(protocol=module.__name__):
                source = ClosingStream([wire, asyncio.Event()])
                streamed = httpx.Response(200, headers={"Content-Type": content_type}, stream=source)
                transport = ClosingTransport(lambda _: streamed)
                client = httpx.AsyncClient(transport=transport)
                settings = module.Settings("http://local.invalid", "test-local")
                with patch.object(module.httpx, "AsyncClient", return_value=client):
                    generator = module.stream_chat(settings, self.messages, [], deadline=time.monotonic()+5)
                    with anyio.CancelScope() as scope:
                        self.assertEqual((await anext(generator))["type"], "attempt")
                        self.assertEqual((await anext(generator))["type"], "text")
                        scope.cancel()
                        await anext(generator)
                    await generator.aclose()
                self.assertTrue(source.closed, "Response stream cleanup was interrupted")
                self.assertTrue(transport.closed, "Owned client cleanup was interrupted")
                self.assertTrue(client.is_closed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
