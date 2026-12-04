"""Train one LoRA policy with DPO, cDPO or rDPO on (possibly corrupted) labels.

Example:
  python -m dpolc.train --config configs/base.yaml --loss dpo --beta 0.1 --arm targeted --eta 0.2 --seed 0

Writes ``paths.runs/<run_id>/``: the LoRA adapter, ``train_log.jsonl`` (one line per
optimiser step) and ``train_summary.json``. Reference log-probs come from the cache, so
no second model is held in memory: the reference is the same network with the LoRA adapter
disabled, scored on the same batch in the same mode, so rounding differences between policy
and reference cancel (at initialisation the margin is exactly zero). Robust losses use
eps = eta, the true flip rate, except in the exploratory tier-5 runs (eps_set, lr_scale).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .config import add_config_args, load_config, save_json, set_seed
from .corrupt import get_flip
from .data import load_split
from .logprobs import collate, pair_sequences, sequence_logprobs
from .losses import LOSSES, margins, pair_loss
from .modeling import end_of_turn_id, get_device, load_base_model, load_tokenizer


@dataclass(frozen=True)
class RunSpec:
    loss: str = "dpo"
    beta: float = 0.1
    arm: str = "clean"     # clean | random | targeted
    eta: float = 0.0
    seed: int = 0
    eps_set: float | None = None   # exploratory: assumed flip rate if not eta (e.g. cDPO on clean data)
    lr_scale: float = 1.0          # exploratory: multiplies train.lr

    def __post_init__(self):
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}")
        if self.arm not in ("clean", "random", "targeted"):
            raise ValueError("arm must be clean, random or targeted")
        if (self.arm == "clean") != (self.eta == 0):
            raise ValueError("Use arm=clean exactly when eta=0")

    @property
    def eps(self) -> float:
        return self.eta if self.eps_set is None else self.eps_set

    @property
    def run_id(self) -> str:
        rid = f"{self.loss}_b{self.beta:g}_{self.arm}_e{self.eta:.2f}_s{self.seed}"
        if self.eps_set is not None:
            rid += f"_eps{self.eps_set:.2f}"
        if self.lr_scale != 1.0:
            rid += f"_lr{self.lr_scale:g}"
        return rid


def run_dir(cfg: dict, spec: RunSpec) -> Path:
    return Path(cfg["paths"]["runs"]) / spec.run_id


def train(cfg: dict, spec: RunSpec) -> dict:
    from peft import LoraConfig, get_peft_model
    from transformers import get_linear_schedule_with_warmup

    out = run_dir(cfg, spec)
    out.mkdir(parents=True, exist_ok=True)
    tcfg, lcfg = cfg["train"], cfg["lora"]
    device = get_device()
    tok = load_tokenizer(cfg["model_name"])
    eot = end_of_turn_id(tok)

    # Data in the run's (possibly flipped) orientation: a flipped pair swaps its responses.
    df = load_split(cfg, "train")
    flip = get_flip(cfg, spec.arm, spec.eta)
    assert len(flip) == len(df)
    chosen, rejected = pair_sequences(tok, df, eot, cfg["data"]["max_response_tokens"])
    win = [r if f else c for c, r, f in zip(chosen, rejected, flip)]
    lose = [c if f else r for c, r, f in zip(chosen, rejected, flip)]

    # Same data order in every run; the seed changes only LoRA init and dropout.
    order = np.random.default_rng(tcfg["data_order_seed"]).permutation(len(df))
    set_seed(spec.seed)
    model = load_base_model(cfg["model_name"], device)
    model = get_peft_model(model, LoraConfig(
        r=lcfg["r"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"],
        target_modules=lcfg["target_modules"], task_type="CAUSAL_LM"))
    if tcfg["grad_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tcfg["lr"] * spec.lr_scale, weight_decay=tcfg["weight_decay"])
    pairs_per_step = tcfg["micro_batch"] * tcfg["grad_accum"]
    steps = math.ceil(len(df) * tcfg["epochs"] / pairs_per_step)
    sched = get_linear_schedule_with_warmup(opt, int(tcfg["warmup_frac"] * steps), steps)
    full_order = np.concatenate([order] * tcfg["epochs"])

    log_f = open(out / "train_log.jsonl", "w")
    t0 = time.time()
    init_gap = None
    diverged = False
    for step in range(steps):
        idx_step = full_order[step * pairs_per_step:(step + 1) * pairs_per_step]
        n_step = len(idx_step)
        stats = {"loss": 0.0, "margin": 0.0, "acc": 0.0, "chosen_reward": 0.0, "rejected_reward": 0.0}
        for s in range(0, n_step, tcfg["micro_batch"]):
            idx = idx_step[s:s + tcfg["micro_batch"]]
            batch = collate([win[i] for i in idx] + [lose[i] for i in idx], tok.pad_token_id, device)
            lp = sequence_logprobs(model, batch)
            with torch.no_grad(), model.disable_adapter():
                ref_lp = sequence_logprobs(model, batch)
            pol_w, pol_l = lp[:len(idx)], lp[len(idx):]
            rw, rl = ref_lp[:len(idx)], ref_lp[len(idx):]
            if init_gap is None:
                # LoRA starts at zero, so policy and in-batch reference must agree exactly.
                init_gap = float((lp.detach() - ref_lp).abs().max())
            m = margins(pol_w, pol_l, rw, rl, spec.beta)
            loss = pair_loss(m, spec.loss, spec.eps).sum() / n_step
            loss.backward()
            with torch.no_grad():
                stats["loss"] += float(loss)
                stats["margin"] += float(m.sum()) / n_step
                stats["acc"] += float((m > 0).float().sum()) / n_step
                stats["chosen_reward"] += float(spec.beta * (pol_w - rw).sum()) / n_step
                stats["rejected_reward"] += float(spec.beta * (pol_l - rl).sum()) / n_step
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, tcfg["max_grad_norm"]))
        if not (math.isfinite(stats["loss"]) and math.isfinite(grad_norm)):
            diverged = True
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        rec = {"step": step + 1, "lr": sched.get_last_lr()[0], "grad_norm": grad_norm,
               "elapsed_s": time.time() - t0, **stats}
        log_f.write(json.dumps(rec) + "\n")
        if (step + 1) % tcfg["log_every"] == 0 or step == 0:
            log_f.flush()
            print(f"[{spec.run_id}] step {step + 1}/{steps} loss {stats['loss']:.4f} "
                  f"margin {stats['margin']:.3f} acc {stats['acc']:.3f} gnorm {grad_norm:.2f}", flush=True)
        if diverged:
            print(f"[{spec.run_id}] non-finite loss or gradient at step {step + 1}; stopping.")
            break
    log_f.close()

    model.save_pretrained(out / "adapter")
    summary = {"spec": asdict(spec), "run_id": spec.run_id, "steps": steps, "steps_done": step + 1,
               "n_flipped": int(flip.sum()), "init_logprob_gap": init_gap, "diverged": diverged,
               "train_seconds": time.time() - t0, "device": str(device), "config": cfg}
    if device.type == "cuda":
        summary["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    save_json(summary, out / "train_summary.json")
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def add_spec_args(parser) -> None:
    parser.add_argument("--loss", default="dpo", choices=LOSSES)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--arm", default="clean", choices=["clean", "random", "targeted"])
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)


def spec_from_args(args) -> RunSpec:
    return RunSpec(args.loss, args.beta, args.arm, args.eta, args.seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    add_spec_args(parser)
    args = parser.parse_args()
    s = train(load_config(args.config, args.sets), spec_from_args(args))
    print(f"done: {s['run_id']} in {s['train_seconds'] / 60:.1f} min; init gap {s['init_logprob_gap']:.2e}")


if __name__ == "__main__":
    main()
