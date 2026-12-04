"""Greedy generation with Hugging Face ``generate`` (left-padded batches, stop at <|im_end|>)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .logprobs import encode_prompt
from .modeling import end_of_turn_id


@torch.no_grad()
def generate(model, tok, prompts: list[str], cfg: dict, device) -> pd.DataFrame:
    """Return one row per prompt: text, response token ids (no end token), length, hit_cap.

    ``length`` counts response tokens excluding the end token, the same definition used for
    the training data. ``hit_cap`` is true when no end token appeared within the budget.
    """
    from tqdm.auto import tqdm

    gcfg = cfg["gen"]
    max_new = gcfg["max_new_tokens"]
    eot = end_of_turn_id(tok)
    stops = {eot, tok.eos_token_id, tok.pad_token_id}
    enc = [encode_prompt(tok, p) for p in prompts]
    order = np.argsort([-len(e) for e in enc], kind="stable")
    resp_ids: list = [None] * len(prompts)
    hit_cap = np.zeros(len(prompts), dtype=bool)
    was_training = model.training
    model.eval()
    for start in tqdm(range(0, len(prompts), gcfg["batch_size"]), desc="generating", leave=False):
        idx = order[start:start + gcfg["batch_size"]]
        T = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), T), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(idx), T), dtype=torch.long)
        for r, i in enumerate(idx):  # left padding
            ids[r, T - len(enc[i]):] = torch.tensor(enc[i])
            attn[r, T - len(enc[i]):] = 1
        out = model.generate(input_ids=ids.to(device), attention_mask=attn.to(device), do_sample=False,
                             max_new_tokens=max_new, eos_token_id=sorted(stops), pad_token_id=tok.pad_token_id,
                             use_cache=True, temperature=None, top_p=None, top_k=None)
        new = out[:, T:].cpu().tolist()
        for r, i in enumerate(idx):
            toks = new[r]
            cut = next((k for k, t in enumerate(toks) if t in stops), None)
            if cut is None:
                hit_cap[i] = True
                cut = len(toks)
            resp_ids[i] = toks[:cut]
    if was_training:
        model.train()
    return pd.DataFrame({
        "text": [tok.decode(r) for r in resp_ids],
        "response_ids": resp_ids,
        "length": [len(r) for r in resp_ids],
        "hit_cap": hit_cap,
    })
