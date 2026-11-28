import asyncio
import json
import unittest
from unittest.mock import patch

from nano_infer.sdk import AsyncEngine, GenerationOptions, IncrementalText, TokenEvent
from nano_infer.server import MODEL_ID, collect_completion, completion_stream, parse_request


class TokenizerStub:
    def decode(self, ids, **_options):
        if ids == [1]:
            return "\ufffd"
        if ids == [1, 2]:
            return "雪"
        return "".join(chr(value) for value in ids)


class BackendStub:
    def __init__(self):
        self.requests = {}
        self.cancelled = []
        self.next_id = 1

    def submit(self, ids, limit, *_options):
        request = self.next_id
        self.next_id += 1
        self.requests[request] = (ids[0], limit)
        return request

    def cancel(self, request):
        self.cancelled.append(request)
        return self.requests.pop(request, None) is not None

    def step(self):
        events = []
        for request, (token, limit) in list(self.requests.items()):
            events.append((request, token, "length" if limit == 1 else None))
            if limit == 1:
                del self.requests[request]
            else:
                self.requests[request] = (token + 1, limit - 1)
        return events

    def stats(self):
        return 0, len(self.requests), 10, 0, 128


class SdkTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        async def dispatch(function, *args):
            await asyncio.sleep(0)
            return function(*args)

        patcher = patch("nano_infer.sdk.asyncio.to_thread", new=dispatch)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_routes_concurrent_results_and_formats_sse(self):
        async with AsyncEngine(BackendStub(), TokenizerStub()) as engine:
            first, second = await asyncio.gather(
                engine.submit([65], GenerationOptions(max_tokens=2)),
                engine.submit([97], GenerationOptions(max_tokens=3)),
            )

            async def drain():
                return [chunk async for chunk in completion_stream(second, engine.tokenizer, True)]

            collected, chunks = await asyncio.gather(collect_completion(first, engine.tokenizer, False), drain())
            self.assertEqual(collected["choices"][0]["text"], "AB")
            self.assertEqual(collected["usage"]["total_tokens"], 3)
            self.assertEqual(chunks.pop(), "data: [DONE]\n\n")
            choices = [json.loads(frame[6:])["choices"][0] for frame in chunks]
            self.assertEqual(choices[0]["delta"], {"role": "assistant"})
            self.assertEqual("".join(choice["delta"].get("content", "") for choice in choices), "abc")
            self.assertEqual(choices[-1]["finish_reason"], "length")
            stats = await engine.metrics()
            self.assertEqual((stats["completed"], stats["generated_tokens"], stats["active"]), (2, 5, 0))

    async def test_cancel_removes_native_request_and_preserves_peers(self):
        backend = BackendStub()
        async with AsyncEngine(backend, TokenizerStub()) as engine:
            cancelled = await engine.submit([65], GenerationOptions(max_tokens=128))
            peer = await engine.submit([102], GenerationOptions(max_tokens=2))
            await cancelled.aclose()
            self.assertIn(cancelled.id, backend.cancelled)
            self.assertEqual([event.token async for event in peer], [102, 103])
            self.assertEqual((await engine.metrics())["cancelled"], 1)

    def test_openai_subset_and_partial_utf8(self):
        prompt, stream, options = parse_request({
            "model": MODEL_ID, "messages": [{"role": "user", "content": "你好"}],
            "stream": True, "max_completion_tokens": 8, "top_p": 0.8, "stop_token_ids": [2],
        }, True)
        self.assertEqual(prompt[0]["content"], "你好")
        self.assertTrue(stream)
        self.assertEqual(options.max_tokens, 8)
        for bad in ({"temperature": float("nan")}, {"n": 2}, {"top_p": 0}, {"tools": []}, {"seed": -1}):
            with self.assertRaises(ValueError):
                parse_request({"prompt": "Hi", **bad}, False)

        text = IncrementalText(TokenizerStub())
        self.assertEqual(text.append(TokenEvent(1, None)), "")
        self.assertEqual(text.append(TokenEvent(2, None)), "雪")
        self.assertEqual(text.append(TokenEvent(99, "stop")), "")
