"""FP32 comparison against the official Qwen checkpoint using the local Transformers oracle."""

import os
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, GenerationConfig

from nano_infer.reference.checkpoint import load_model, read_eos_ids
from nano_infer.reference.model import greedy_tokens
from nano_infer.reference.tokenizer import encode_prompt, load_tokenizer


def capture(model, forward):
    outputs = {}
    decoder = model.model
    modules = [("embedding", decoder.embed_tokens)]
    modules.extend((f"layer.{index}", layer) for index, layer in enumerate(decoder.layers))
    modules.append(("final_norm", decoder.norm))

    def capture_output(name):
        def hook(_module, _inputs, output):
            outputs[name] = (output[0] if isinstance(output, tuple) else output).detach()
        return hook

    hooks = [module.register_forward_hook(capture_output(name)) for name, module in modules]
    try:
        outputs["logits"] = forward()
        return outputs
    finally:
        for hook in hooks:
            hook.remove()


class QwenComparison(unittest.TestCase):
    @torch.inference_mode()
    def test_checkpoint_matches_transformers(self) -> None:
        model_dir = Path(os.environ["NANOINFER_QWEN_MODEL"])
        tokenizer = load_tokenizer(model_dir)
        prompts = [encode_prompt(tokenizer, text) for text in (
            "用两句话解释什么是 GPU。", "Explain what a GPU does in two sentences.",
        )]
        model = load_model(model_dir, torch.device("cpu"), torch.float32)
        eos_ids = read_eos_ids(model_dir, model.config.vocab_size)
        results = [
            (capture(model, lambda: model(ids)), list(greedy_tokens(model, ids, 8, eos_ids)))
            for ids in prompts
        ]
        del model

        oracle = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.float32, attn_implementation="eager",
            local_files_only=True, trust_remote_code=False, use_safetensors=True,
        ).eval()
        generation = GenerationConfig(
            do_sample=False, use_cache=False, max_new_tokens=8,
            eos_token_id=sorted(eos_ids), pad_token_id=tokenizer.pad_token_id,
        )
        for index, (ids, (actual, generated)) in enumerate(zip(prompts, results, strict=True)):
            with self.subTest(prompt=index):
                expected = capture(oracle, lambda: oracle(ids, use_cache=False).logits)
                self.assertEqual(actual.keys(), expected.keys())
                max_abs_error = 0.0
                for name, value in actual.items():
                    torch.testing.assert_close(
                        value, expected[name], rtol=1e-4, atol=1e-4, msg=lambda msg: f"{name}: {msg}",
                    )
                    max_abs_error = max(max_abs_error, (value - expected[name]).abs().max().item())
                tokens = oracle.generate(ids, generation_config=generation, attention_mask=torch.ones_like(ids))
                self.assertEqual(generated, tokens[0, ids.shape[1]:].tolist())
                print(f"prompt={index} compared_tensors={len(actual)} max_abs_error={max_abs_error:.8g} greedy_tokens={len(generated)}")
