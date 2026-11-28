"""Asynchronous request routing for the single-GPU native scheduler."""

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator


@dataclass(frozen=True)
class GenerationOptions:
    max_tokens: int = 64
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    seed: int = 0
    stop_token_ids: tuple[int, ...] = ()

    def __post_init__(self):
        for key, value, minimum, maximum in (
            ("max_tokens", self.max_tokens, 1, 2**31 - 1),
            ("top_k", self.top_k, 0, 2**31 - 1),
            ("seed", self.seed, 0, 2**64 - 1),
        ):
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{key} must be an integer between {minimum} and {maximum}")
        if type(self.temperature) not in (float, int) or not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if type(self.top_p) not in (float, int) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be greater than 0 and at most 1")
        if not isinstance(self.stop_token_ids, (list, tuple)) or any(
            type(token) is not int or not 0 <= token <= 2**63 - 1 for token in self.stop_token_ids
        ):
            raise ValueError("stop_token_ids must contain nonnegative token integers")


@dataclass(frozen=True)
class TokenEvent:
    token: int
    finish_reason: str | None


class Request:
    def __init__(self, engine, request_id: int, input_tokens: int, events: asyncio.Queue):
        self._engine = engine
        self.id = request_id
        self.input_tokens = input_tokens
        self._events = events
        self._finished = False

    def __aiter__(self) -> AsyncIterator[TokenEvent]:
        return self

    async def __anext__(self) -> TokenEvent:
        if self._finished:
            raise StopAsyncIteration
        event = await self._events.get()
        if isinstance(event, Exception):
            self._finished = True
            raise event
        if event.finish_reason is not None:
            self._finished = True
        return event

    async def aclose(self) -> None:
        if not self._finished:
            await self._engine.cancel(self.id)
            self._finished = True


class IncrementalText:
    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self._tokens = []
        self.text = ""

    def append(self, event: TokenEvent) -> str:
        if event.finish_reason != "stop":
            self._tokens.append(event.token)
        text = self._tokenizer.decode(
            self._tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )
        if event.finish_reason is None:
            # Byte-level tokenizers can end a prefix in a partial UTF-8 sequence.
            text = text.rstrip("\ufffd")
        if not text.startswith(self.text):
            raise RuntimeError("Tokenizer revised text already sent to the client")
        delta = text[len(self.text):]
        self.text = text
        return delta


class AsyncEngine:
    def __init__(self, backend, tokenizer):
        self._backend = backend
        self.tokenizer = tokenizer
        self._gate = asyncio.Lock()
        self._wake = asyncio.Event()
        self._requests: dict[int, asyncio.Queue] = {}
        self._worker: asyncio.Task | None = None
        self._closed = False
        self._failure: Exception | None = None
        self._counts = {"submitted": 0, "completed": 0, "cancelled": 0, "generated_tokens": 0}

    @classmethod
    def load(cls, model_dir: Path, *, dtype="fp16", device=0, blocks=256, block_size=16,
             max_active=8, token_budget=512):
        from _nanoinfer_native import Engine
        from .reference.tokenizer import load_tokenizer

        tokenizer = load_tokenizer(model_dir)
        backend = Engine(str(model_dir.resolve()), dtype, device, blocks, block_size, max_active, token_budget)
        return cls(backend, tokenizer)

    async def __aenter__(self):
        if self._worker is not None or self._closed:
            raise RuntimeError("The SDK worker can only be started once")
        self._worker = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, *_exc):
        self._closed = True
        self._wake.set()
        if self._worker is not None:
            await self._worker
        await self._fail_requests(RuntimeError("The SDK worker closed"))

    def encode(self, prompt) -> list[int]:
        if isinstance(prompt, str):
            return self.tokenizer.encode(prompt, add_special_tokens=False)
        return self.tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True, return_dict=False)

    async def submit(self, tokens: list[int], options: GenerationOptions = GenerationOptions()) -> Request:
        async with self._gate:
            if self._closed or self._worker is None or self._failure is not None:
                raise RuntimeError("The SDK worker is unavailable")
            job = asyncio.create_task(asyncio.to_thread(
                self._backend.submit, tokens, options.max_tokens, options.temperature, options.top_k,
                options.top_p, options.seed, list(options.stop_token_ids),
            ))
            try:
                request_id = await asyncio.shield(job)
            except asyncio.CancelledError as cancellation:
                try:
                    request_id = await job
                    await asyncio.to_thread(self._backend.cancel, request_id)
                finally:
                    raise cancellation
            events: asyncio.Queue = asyncio.Queue()
            self._requests[request_id] = events
            self._counts["submitted"] += 1
            self._wake.set()
            return Request(self, request_id, len(tokens), events)

    async def cancel(self, request_id: int) -> bool:
        async with self._gate:
            if request_id not in self._requests:
                return False
            result = await asyncio.to_thread(self._backend.cancel, request_id)
            events = self._requests.pop(request_id)
            events.put_nowait(RuntimeError("Generation cancelled"))
            self._counts["cancelled"] += 1
            return result

    @property
    def healthy(self) -> bool:
        return self._worker is not None and not self._closed and self._failure is None

    async def metrics(self) -> dict:
        async with self._gate:
            pending, active, free_blocks, reserved_blocks, workspace_bytes = await asyncio.to_thread(self._backend.stats)
            return {
                **self._counts, "pending": pending, "active": active, "free_blocks": free_blocks,
                "reserved_blocks": reserved_blocks, "workspace_bytes": workspace_bytes,
            }

    async def _fail_requests(self, error: Exception) -> None:
        async with self._gate:
            requests = self._requests
            self._requests = {}
            for request_id, events in requests.items():
                events.put_nowait(error)
                await asyncio.to_thread(self._backend.cancel, request_id)

    async def _run(self) -> None:
        try:
            while not self._closed:
                await self._wake.wait()
                if self._closed:
                    break
                async with self._gate:
                    if not self._requests:
                        self._wake.clear()
                        continue
                    events = await asyncio.to_thread(self._backend.step)
                    if not events:
                        raise RuntimeError("Native scheduler did not advance")
                    for request_id, token, finish in events:
                        queue = self._requests[request_id]
                        queue.put_nowait(TokenEvent(token, finish))
                        self._counts["generated_tokens"] += 1
                        if finish is not None:
                            del self._requests[request_id]
                            self._counts["completed"] += 1
        except Exception as error:
            self._failure = error
            await self._fail_requests(RuntimeError(f"Native scheduler failed: {error}"))
