"""Serve the native NanoInfer scheduler with a local OpenAI-compatible API."""

import argparse
import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

from .sdk import AsyncEngine, GenerationOptions, IncrementalText

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
_COMMON_FIELDS = {
    "model", "max_tokens", "max_completion_tokens", "temperature", "top_k",
    "top_p", "seed", "stop_token_ids", "stream", "n",
}


def parse_request(body: dict, chat: bool):
    field = "messages" if chat else "prompt"
    unexpected = body.keys() - _COMMON_FIELDS - {field}
    if unexpected:
        raise ValueError(f"Unsupported request options: {', '.join(sorted(unexpected))}")
    if body.get("model", MODEL_ID) != MODEL_ID or type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
        raise ValueError("Request must select the local model and one completion")
    stream = body.get("stream", False)
    if type(stream) is not bool:
        raise ValueError("stream must be a boolean")
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise ValueError("Use a single token limit")
    prompt = body.get(field)
    if chat:
        if not isinstance(prompt, list) or not prompt:
            raise ValueError("messages must contain a text-only chat history")
        for message in prompt:
            if (not isinstance(message, dict) or set(message) != {"role", "content"} or
                    message["role"] not in ("system", "user", "assistant") or
                    not isinstance(message["content"], str)):
                raise ValueError("Each message requires a system, user or assistant role and text content")
    elif not isinstance(prompt, str) or not prompt:
        raise ValueError("prompt must be a nonempty string")
    options = GenerationOptions(
        max_tokens=body.get("max_tokens", body.get("max_completion_tokens", 64)),
        temperature=body.get("temperature", 0.0),
        top_k=body.get("top_k", 0),
        top_p=body.get("top_p", 1.0),
        seed=body.get("seed", 0),
        stop_token_ids=body.get("stop_token_ids", ()),
    )
    return prompt, stream, options


def response_header(request_id: int, chat: bool, streaming: bool):
    return {
        "id": f"chatcmpl-{request_id}" if chat else f"cmpl-{request_id}",
        "object": ("chat.completion.chunk" if streaming else "chat.completion") if chat else "text_completion",
        "model": MODEL_ID,
        "created": int(time.time()),
    }


def sse(body: dict) -> str:
    return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"


async def completion_stream(request, tokenizer, chat):
    header = response_header(request.id, chat, True)
    decoder = IncrementalText(tokenizer)
    try:
        if chat:
            yield sse({**header, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
        async for event in request:
            delta = decoder.append(event)
            if delta or event.finish_reason is not None:
                content = {"delta": {"content": delta}} if chat else {"text": delta}
                yield sse({**header, "choices": [{"index": 0, **content, "finish_reason": event.finish_reason}]})
    except (RuntimeError, ValueError) as error:
        yield sse({"error": {"message": str(error), "type": "server_error"}})
    finally:
        await asyncio.shield(request.aclose())
    yield "data: [DONE]\n\n"


async def collect_completion(request, tokenizer, chat):
    decoder = IncrementalText(tokenizer)
    count = 0
    finish_reason = None
    try:
        async for event in request:
            decoder.append(event)
            count += 1
            finish_reason = event.finish_reason
    finally:
        await asyncio.shield(request.aclose())
    content = {"message": {"role": "assistant", "content": decoder.text}} if chat else {"text": decoder.text}
    return {
        **response_header(request.id, chat, False),
        "choices": [{"index": 0, **content, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": request.input_tokens,
            "completion_tokens": count,
            "total_tokens": request.input_tokens + count,
        },
    }


def create_app(engine: AsyncEngine):
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse, StreamingResponse

    @asynccontextmanager
    async def lifespan(_app):
        async with engine:
            yield

    app = FastAPI(title="NanoInfer", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return JSONResponse({"status": "ok" if engine.healthy else "unavailable"},
                            status_code=200 if engine.healthy else 503)

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local", "created": 0}]}

    @app.get("/metrics")
    async def metrics():
        return await engine.metrics()

    async def complete(body, chat):
        try:
            prompt, stream, options = parse_request(body, chat)
            request = await engine.submit(engine.encode(prompt), options)
            if stream:
                return StreamingResponse(completion_stream(request, engine.tokenizer, chat),
                                         media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
            return await collect_completion(request, engine.tokenizer, chat)
        except ValueError as error:
            return JSONResponse({"error": {"message": str(error), "type": "invalid_request_error"}}, status_code=400)
        except RuntimeError as error:
            return JSONResponse({"error": {"message": str(error), "type": "server_error"}}, status_code=503)

    @app.post("/v1/completions")
    async def completions(body: dict):
        return await complete(body, False)

    @app.post("/v1/chat/completions")
    async def chat_completions(body: dict):
        return await complete(body, True)

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp16")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--blocks", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-active", type=int, default=8)
    parser.add_argument("--token-budget", type=int, default=512)
    args = parser.parse_args()

    try:
        import uvicorn

        engine = AsyncEngine.load(
            args.model_dir, dtype=args.dtype, device=args.device, blocks=args.blocks,
            block_size=args.block_size, max_active=args.max_active, token_budget=args.token_budget,
        )
        app = create_app(engine)
    except (OSError, ImportError, ValueError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Could not start NanoInfer: {error}\n")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
