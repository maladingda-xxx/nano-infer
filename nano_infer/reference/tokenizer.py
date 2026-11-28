"""Use the model's local Qwen tokenizer and chat template."""

from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase
from torch import Tensor


def load_tokenizer(model_dir: Path) -> PreTrainedTokenizerBase:
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Local model directory does not exist: {model_dir}")
    return AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)


def encode_prompt(tokenizer: PreTrainedTokenizerBase, prompt: str) -> Tensor:
    return encode_messages(tokenizer, [{"role": "user", "content": prompt}])


def encode_messages(tokenizer: PreTrainedTokenizerBase, messages: list[dict[str, str]]) -> Tensor:
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=False, return_tensors="pt",
    )
