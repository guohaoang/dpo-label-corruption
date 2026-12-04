"""Model, tokenizer and device helpers shared by training, scoring and generation."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_dtype(device: torch.device) -> torch.dtype:
    """bf16 on CUDA; fp32 elsewhere (MPS/CPU bf16 support is uneven and the quickstart model is small)."""
    return torch.bfloat16 if device.type == "cuda" else torch.float32


def load_tokenizer(model_name: str):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def end_of_turn_id(tok) -> int:
    """Token that closes an assistant turn (``<|im_end|>`` for Qwen chat models)."""
    tid = tok.convert_tokens_to_ids("<|im_end|>")
    if tid is None or tid == tok.unk_token_id:
        tid = tok.eos_token_id
    return int(tid)


def load_base_model(model_name: str, device: torch.device):
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=get_dtype(device))
    model.to(device)
    model.config.use_cache = False
    return model


def load_policy(model_name: str, adapter_dir: str | Path | None, device: torch.device):
    """Base model with the LoRA adapter from ``adapter_dir`` attached (not merged).

    Keeping the adapter separate lets callers score the reference policy with
    ``with model.disable_adapter():`` on the same weights. With ``adapter_dir=None``
    the plain base model is returned.
    """
    model = load_base_model(model_name, device)
    if adapter_dir is None:
        return model
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.to(device)
    model.eval()
    return model
