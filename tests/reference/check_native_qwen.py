"""Compare native Qwen2 with the eager Reference on local checkpoint prompts."""

import argparse
import json
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch

from nano_infer.native import run_native
from nano_infer.reference.checkpoint import load_model, read_eos_ids
from nano_infer.reference.model import greedy_tokens
from nano_infer.reference.tokenizer import encode_prompt, load_tokenizer


def capture(model, ids):
    layers = []
    with ExitStack() as hooks:
        for block in model.model.layers:
            hook = block.register_forward_hook(lambda _m, _i, output: layers.append(output[0].cpu()))
            hooks.callback(hook.remove)
        logits = model(ids)[0].cpu()
    return torch.stack(layers), logits


def assert_fp16_logits(actual, expected, top_k=64, rtol=5e-2, atol=5e-2):
    """Check FP16 logits by their greedy decision and distribution head.

    Twenty-four FP16 decoder layers leave near-zero tail logits with absolute
    errors above a fixed tolerance, while the argmax and top-ranked values stay
    stable. The head is the part that determines generation.
    """
    actual = actual.float()
    expected = expected.float()
    if not torch.equal(actual.argmax(dim=-1), expected.argmax(dim=-1)):
        raise AssertionError("FP16 logits select a different argmax")
    width = min(top_k, actual.shape[-1])
    actual_top = torch.topk(actual, width, dim=-1).values
    expected_top = torch.topk(expected, width, dim=-1).values
    torch.testing.assert_close(
        actual_top, expected_top, rtol=rtol, atol=atol,
        msg=lambda message: f"FP16 top-{width} logits: {message}",
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--cache", action="store_true", help="Compare cached forward and generation as well")
    parser.add_argument("--long-run", action="store_true", help="Generate 256 cached tokens while ignoring EOS")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.exit(1, "CUDA is unavailable in this process\n")
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    tokenizer = load_tokenizer(args.model_dir)
    prompts = [encode_prompt(tokenizer, prompt).to(device) for prompt in ("什么是 GPU？", "What does a GPU do?")]

    for dtype, tag, rtol, atol in ((torch.float32, "fp32", 5e-4, 1e-3), (torch.float16, "fp16", 2e-2, 5e-2)):
        model = load_model(args.model_dir, device, dtype)
        eos = read_eos_ids(args.model_dir, model.config.vocab_size)
        expected = [(capture(model, ids), list(greedy_tokens(model, ids, 8, eos))) for ids in prompts]
        del model
        torch.cuda.empty_cache()
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "layers.bin"
            for index, (ids, ((layers_ref, logits_ref), ids_ref)) in enumerate(zip(prompts, expected, strict=True)):
                prompt = ids[0].tolist()
                result = run_native(args.binary, args.model_dir, prompt, "forward", tag, str(trace))
                logits = torch.frombuffer(bytearray(result.stdout), dtype=dtype).reshape(logits_ref.shape)
                layers = torch.frombuffer(bytearray(trace.read_bytes()), dtype=dtype).reshape(layers_ref.shape)
                if dtype == torch.float16:
                    assert_fp16_logits(logits, logits_ref)
                    # One FP16 ulp at the largest activation bounds inherited
                    # absolute error at near-zero elements; rtol still checks
                    # every large element.
                    hidden_atol = max(atol, 2**-10 * float(layers_ref.abs().max()))
                    torch.testing.assert_close(layers, layers_ref, rtol=rtol, atol=hidden_atol)
                else:
                    torch.testing.assert_close(logits, logits_ref, rtol=rtol, atol=atol)
                    torch.testing.assert_close(layers, layers_ref, rtol=rtol, atol=atol)
                generated = run_native(args.binary, args.model_dir, prompt, "generate", tag, "8")
                new_ids = json.loads(generated.stdout)
                if new_ids != ids_ref:
                    raise AssertionError(f"{tag} prompt={index} native IDs {new_ids} differ from {ids_ref}")
                if args.cache:
                    cached = run_native(args.binary, args.model_dir, prompt, "cached-forward", tag, str(len(prompt) // 2))
                    cached_logits = torch.frombuffer(bytearray(cached.stdout), dtype=dtype).reshape(logits.shape)
                    if dtype == torch.float16:
                        assert_fp16_logits(cached_logits, logits)
                    else:
                        torch.testing.assert_close(cached_logits, logits, rtol=rtol, atol=atol)
                    cached_gen = run_native(args.binary, args.model_dir, prompt, "generate-cached", tag, "8")
                    if json.loads(cached_gen.stdout) != new_ids:
                        raise AssertionError(f"{tag} prompt={index} cached greedy IDs differ")
                    print(json.dumps({"cache": True, "dtype": tag, "prompt": index, **json.loads(cached_gen.stderr)}))
                print(json.dumps({
                    "dtype": tag, "prompt": index, "layers": layers.shape[0],
                    "layer_max_error": (layers.float() - layers_ref.float()).abs().max().item(),
                    "logit_max_error": (logits.float() - logits_ref.float()).abs().max().item(),
                    "generation": tokenizer.decode(new_ids, skip_special_tokens=True),
                    **json.loads(generated.stderr),
                }, ensure_ascii=False))
    if args.long_run:
        prompt = prompts[0][0].tolist()
        for index in range(3):
            result = run_native(args.binary, args.model_dir, prompt, "generate-cached", "fp16", "256", "--ignore-eos")
            if len(json.loads(result.stdout)) != 256:
                raise AssertionError("The cached generation did not return 256 tokens")
            print(json.dumps({"trial": index, "ignore_eos": True, **json.loads(result.stderr)}))


if __name__ == "__main__":
    main()
