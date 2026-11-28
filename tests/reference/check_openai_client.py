"""Exercise the local service with the official OpenAI Python SDK."""

import argparse
from concurrent.futures import ThreadPoolExecutor

from nano_infer.server import MODEL_ID


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    args = parser.parse_args()
    from openai import OpenAI

    with OpenAI(api_key="local-nanoinfer", base_url=args.base_url, timeout=120, max_retries=0) as client:
        assert MODEL_ID in {model.id for model in client.models.list().data}

        def chat():
            options = {
                "model": MODEL_ID, "messages": [{"role": "user", "content": "什么是 GPU？"}],
                "max_tokens": 8, "temperature": 0,
            }
            text = client.chat.completions.create(**options).choices[0].message.content
            with client.chat.completions.create(**options, stream=True) as stream:
                streamed = "".join(chunk.choices[0].delta.content or "" for chunk in stream)
            assert streamed == text
            return text

        def completion():
            options = {"model": MODEL_ID, "prompt": "A graphics processing unit is", "max_tokens": 8, "temperature": 0}
            text = client.completions.create(**options).choices[0].text
            with client.completions.create(**options, stream=True) as stream:
                streamed = "".join(chunk.choices[0].text for chunk in stream)
            assert streamed == text
            return text

        with ThreadPoolExecutor(max_workers=2) as pool:
            chat_result = pool.submit(chat)
            completion_result = pool.submit(completion)
            print({"chat": chat_result.result(), "completion": completion_result.result()})


if __name__ == "__main__":
    main()
