# Native SDK and Local Service

The C++ scheduler owns the paged KV pool and executes one CUDA stream. The optional pybind11 extension gives Python an engine with submit, step, cancel and stats methods. The SDK handles tokenization and per-request events. Greedy uses GPU Argmax. Temperature sampling copies one vocabulary row per sampling request to the CPU and applies top-k and top-p with a request-local seed. Native EOS and explicit stop IDs terminate generation. The service omits the selected stop token from the response text.

## Build

Use Python with its development headers and the packages in `requirements/service.txt`. Use the same local tokenizer environment as the Reference. With those dependencies available, configure the optional module using its environment's `pybind11` CMake package.

```bash
mkdir -p build-service/nvcc-tmp
export TMPDIR="$PWD/build-service/nvcc-tmp"
py="$HOME/ai_infra/.venv/bin/python"
export PYTHONPATH="$PWD:$PWD/build-service:$PWD/.cache/reference/dependencies:$PWD/.cache/service/dependencies"
cmake -S . -B build-service -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DNANOINFER_BUILD_PYTHON=ON -DPython_EXECUTABLE="$py" -Dpybind11_DIR="$("$py" -m pybind11 --cmakedir)"
cmake --build build-service
```

The default CMake build runs without those optional Python build requirements. [pybind11 CMake documentation](https://pybind11.readthedocs.io/en/stable/compiling.html)

## Run

```bash
model=/mnt/e/NanoInfer/models/Qwen2.5-0.5B-Instruct
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$py" -B -m nano_infer.server --model-dir "$model" --host 127.0.0.1 --port 8000
```

Use another terminal with the same Python environment to run the client.

```bash
"$py" -B tests/reference/check_openai_client.py --base-url http://127.0.0.1:8000/v1
```

| Route | Behavior |
| --- | --- |
| `GET /health` | Reports worker availability. |
| `GET /v1/models` | Lists the local Qwen2.5-0.5B-Instruct model. |
| `POST /v1/completions` | Accepts one text prompt and returns text or SSE. |
| `POST /v1/chat/completions` | Accepts one text-only chat history and applies the local chat template. |
| `GET /metrics` | Returns counts, request state, free and reserved blocks and workspace bytes. |

Generation accepts one completion, `max_tokens` or `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `seed`, and the `stop_token_ids` extension. Close the SDK iterator to cancel; the SSE endpoint also closes the request when its stream closes. The compatibility surface is text-only. Structured outputs, string stop sequences, multiple completions, tool calls and multimodal input are outside this API. [FastAPI streaming response documentation](https://fastapi.tiangolo.com/advanced/custom-response/#streamingresponse)
