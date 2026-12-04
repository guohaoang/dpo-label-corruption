"""Summed response log-probabilities under the chat template.

A sequence is  [chat-templated prompt incl. assistant header] + [response tokens] + [<|im_end|>].
Only the response tokens and the closing end-of-turn token are scored; including the end
token lets the model learn when to stop, which is what length drift measures.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def prompt_text(tok, prompt: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True)


def encode_prompt(tok, prompt: str) -> list[int]:
    return tok(prompt_text(tok, prompt), add_special_tokens=False)["input_ids"]


def encode_response(tok, response: str, eot_id: int, max_tokens: int | None = None) -> list[int]:
    ids = tok(response, add_special_tokens=False)["input_ids"]
    if max_tokens is not None:
        ids = ids[:max_tokens]
    return ids + [eot_id]


@dataclass
class Seq:
    prompt: list[int]
    response: list[int]  # scored tokens (response + end token when present)


def collate(seqs: list[Seq], pad_id: int, device) -> dict[str, torch.Tensor]:
    """Right-pad a list of sequences. ``score_mask`` marks the scored (response) tokens."""
    lens = [len(s.prompt) + len(s.response) for s in seqs]
    T = max(lens)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), T), dtype=torch.long)
    score = torch.zeros((len(seqs), T), dtype=torch.bool)
    for i, s in enumerate(seqs):
        full = s.prompt + s.response
        ids[i, :len(full)] = torch.tensor(full)
        attn[i, :len(full)] = 1
        score[i, len(s.prompt):len(full)] = True
    return {"input_ids": ids.to(device), "attention_mask": attn.to(device), "score_mask": score.to(device)}


def token_logprobs_sum(logits: torch.Tensor, input_ids: torch.Tensor, score_mask: torch.Tensor,
                       chunk: int = 2048) -> torch.Tensor:
    """Sum of log p(token) over positions in ``score_mask``, computed in fp32 in chunks.

    ``logits[:, t]`` predicts ``input_ids[:, t + 1]``.
    """
    logits = logits[:, :-1]
    targets = input_ids[:, 1:]
    mask = score_mask[:, 1:]
    rows = torch.arange(mask.shape[0], device=mask.device).unsqueeze(1).expand_as(mask)[mask]
    sel_logits = logits[mask]
    sel_targets = targets[mask]
    out = torch.zeros(mask.shape[0], dtype=torch.float32, device=logits.device)
    for s in range(0, sel_logits.shape[0], chunk):
        lg = sel_logits[s:s + chunk].float()
        lp = lg.gather(-1, sel_targets[s:s + chunk, None]).squeeze(-1) - torch.logsumexp(lg, dim=-1)
        out = out.index_add(0, rows[s:s + chunk], lp)
    return out


def sequence_logprobs(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    return token_logprobs_sum(logits, batch["input_ids"], batch["score_mask"])


@torch.no_grad()
def score_sequences(model, seqs: list[Seq], pad_id: int, device, batch_size: int,
                    desc: str = "scoring") -> np.ndarray:
    """Summed log-probs for many sequences, batched by length to reduce padding."""
    from tqdm.auto import tqdm

    model.eval()
    order = np.argsort([-(len(s.prompt) + len(s.response)) for s in seqs], kind="stable")
    out = np.zeros(len(seqs), dtype=np.float64)
    for start in tqdm(range(0, len(seqs), batch_size), desc=desc, leave=False):
        idx = order[start:start + batch_size]
        batch = collate([seqs[i] for i in idx], pad_id, device)
        out[idx] = sequence_logprobs(model, batch).float().cpu().numpy()
    return out


def pair_sequences(tok, df, eot_id: int, max_resp: int | None = None) -> tuple[list[Seq], list[Seq]]:
    """Chosen and rejected sequences for every row of a pairs frame (clean orientation)."""
    chosen, rejected = [], []
    for p, c, r in zip(df["prompt"], df["chosen"], df["rejected"]):
        pid = encode_prompt(tok, p)
        chosen.append(Seq(pid, encode_response(tok, c, eot_id, max_resp)))
        rejected.append(Seq(pid, encode_response(tok, r, eot_id, max_resp)))
    return chosen, rejected
