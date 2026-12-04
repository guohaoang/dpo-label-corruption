"""Diagnostics on Modal for the timed clean run (dpo_b0.1_clean_e0.00_s0).

  modal run scripts/debug_numerics.py

1. Where does the 1.5-nat gap between the policy at initialisation and the cached reference
   come from? Score the first training micro-batch with the base model (bf16) as a training
   batch, one sequence at a time, and in fp32, and compare each with the cache.
2. Does scoring the reference in the same batch with the adapter disabled remove the gap?
3. Recompute the last training step (16 pairs) with the saved adapter, to check its logged
   loss (0.6931467, almost exactly ln 2) against its logged mean margin (0.629).
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import modal_app  # noqa: E402

app = modal.App("dpolc-debug", image=modal_app.image.add_local_file(modal_app.HERE / "modal_app.py", "/root/modal_app.py"))


@app.function(gpu=modal_app.GPU, volumes={modal_app.VOL_ROOT: modal_app.vol}, timeout=1800)
def debug() -> dict:
    import math

    import numpy as np
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model

    from dpolc.data import load_split
    from dpolc.logprobs import collate, pair_sequences, sequence_logprobs
    from dpolc.losses import margins, pair_loss
    from dpolc.modeling import end_of_turn_id, load_base_model, load_tokenizer
    from dpolc.ref_cache import load_ref

    cfg = modal_app._cfg("", "")
    dev = torch.device("cuda")
    tok = load_tokenizer(cfg["model_name"])
    df = load_split(cfg, "train")
    ref = load_ref(cfg, "train").set_index("idx").loc[df["idx"]]
    win, lose = pair_sequences(tok, df, end_of_turn_id(tok), cfg["data"]["max_response_tokens"])
    ref_w, ref_l = ref["ref_chosen"].to_numpy(), ref["ref_rejected"].to_numpy()
    order = np.random.default_rng(cfg["train"]["data_order_seed"]).permutation(len(df))
    mb = cfg["train"]["micro_batch"]
    out: dict = {}

    def score(model, idx):
        batch = collate([win[i] for i in idx] + [lose[i] for i in idx], tok.pad_token_id, dev)
        with torch.no_grad():
            lp = sequence_logprobs(model, batch).double().cpu().numpy()
        return lp[:len(idx)], lp[len(idx):]

    idx0 = order[:mb]
    cache0 = np.concatenate([ref_w[idx0], ref_l[idx0]])
    resp_len = np.array([len(win[i].response) for i in idx0] + [len(lose[i].response) for i in idx0])

    # 1. Base model in bf16: training-shaped batch vs cache, and single sequences vs cache.
    base = load_base_model(cfg["model_name"], dev)
    base.eval()
    bw, bl = score(base, idx0)
    batch_bf16 = np.concatenate([bw, bl])
    single = []
    for i in idx0:
        single.append(score(base, [i]))
    single_bf16 = np.concatenate([[s[0][0] for s in single], [s[1][0] for s in single]])
    out["bf16_trainbatch_vs_cache_maxabs"] = float(np.abs(batch_bf16 - cache0).max())
    out["bf16_single_vs_cache_maxabs"] = float(np.abs(single_bf16 - cache0).max())
    out["bf16_trainbatch_vs_single_maxabs"] = float(np.abs(batch_bf16 - single_bf16).max())
    out["corr_absgap_with_length"] = float(np.corrcoef(np.abs(batch_bf16 - cache0), resp_len)[0, 1])
    out["mean_signed_gap"] = float((batch_bf16 - cache0).mean())

    # 2. Fresh LoRA (B = 0): policy vs in-batch reference with the adapter disabled.
    lcfg = cfg["lora"]
    pol = get_peft_model(base, LoraConfig(r=lcfg["r"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"],
                                          target_modules=lcfg["target_modules"], task_type="CAUSAL_LM"))
    pol.train()
    pw, pl = score(pol, idx0)
    with pol.disable_adapter():
        rw_in, rl_in = score(pol, idx0)
    out["init_policy_vs_inbatch_ref_maxabs"] = float(np.abs(np.concatenate([pw - rw_in, pl - rl_in])).max())
    out["init_policy_vs_cache_maxabs"] = float(np.abs(np.concatenate([pw, pl]) - cache0).max())
    out["init_margin_beta1_cache_maxabs"] = float(np.abs((pw - ref_w[idx0]) - (pl - ref_l[idx0])).max())
    del pol, base
    torch.cuda.empty_cache()

    # 1b. fp32: batch vs single (are differences purely bf16 rounding?).
    base32 = load_base_model(cfg["model_name"], torch.device("cpu")).float().to(dev)
    base32.eval()
    fw, fl = score(base32, idx0)
    s32 = [score(base32, [i]) for i in idx0]
    f_single = np.concatenate([[s[0][0] for s in s32], [s[1][0] for s in s32]])
    out["fp32_batch_vs_single_maxabs"] = float(np.abs(np.concatenate([fw, fl]) - f_single).max())
    out["bf16_cache_vs_fp32_maxabs"] = float(np.abs(cache0 - f_single).max())
    del base32
    torch.cuda.empty_cache()

    # 3. Last training step with the saved adapter.
    steps = math.ceil(len(df) / (mb * cfg["train"]["grad_accum"]))
    last = order[(steps - 1) * mb * cfg["train"]["grad_accum"]:]
    base = load_base_model(cfg["model_name"], dev)
    pol = PeftModel.from_pretrained(base, f"{cfg['paths']['runs']}/dpo_b0.1_clean_e0.00_s0/adapter").to(dev)
    pol.eval()
    rows = []
    for s in range(0, len(last), mb):
        idx = last[s:s + mb]
        pw, pl = score(pol, idx)
        m = margins(torch.tensor(pw), torch.tensor(pl), torch.tensor(ref_w[idx]), torch.tensor(ref_l[idx]), 0.1)
        rows += list(zip(m.tolist(), pair_loss(m, "dpo").tolist()))
    m_all = np.array([r[0] for r in rows])
    l_all = np.array([r[1] for r in rows])
    out["last_step"] = {"n_pairs": len(last), "mean_margin": float(m_all.mean()), "mean_loss": float(l_all.mean()),
                        "acc": float((m_all > 0).mean()), "margins": [round(x, 3) for x in m_all.tolist()],
                        "losses": [round(x, 3) for x in l_all.tolist()]}
    return out


@app.function(gpu=modal_app.GPU, volumes={modal_app.VOL_ROOT: modal_app.vol}, timeout=1800)
def debug_mode() -> dict:
    """Which factor moves the scores: train vs eval mode, or wrapping in PEFT?"""
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model

    from dpolc.data import load_split
    from dpolc.logprobs import collate, pair_sequences, sequence_logprobs
    from dpolc.modeling import end_of_turn_id, load_base_model, load_tokenizer
    from dpolc.ref_cache import load_ref

    cfg = modal_app._cfg("", "")
    dev = torch.device("cuda")
    tok = load_tokenizer(cfg["model_name"])
    df = load_split(cfg, "train")
    ref = load_ref(cfg, "train").set_index("idx").loc[df["idx"]]
    win, lose = pair_sequences(tok, df, end_of_turn_id(tok), cfg["data"]["max_response_tokens"])
    order = np.random.default_rng(cfg["train"]["data_order_seed"]).permutation(len(df))
    idx = order[:cfg["train"]["micro_batch"]]
    cache = np.concatenate([ref["ref_chosen"].to_numpy()[idx], ref["ref_rejected"].to_numpy()[idx]])
    batch = collate([win[i] for i in idx] + [lose[i] for i in idx], tok.pad_token_id, dev)

    def lp(model):
        with torch.no_grad():
            return sequence_logprobs(model, batch).double().cpu().numpy()

    out = {}
    base = load_base_model(cfg["model_name"], dev)
    base.eval(); a = lp(base)
    base.train(); b = lp(base)
    out["base_eval_vs_cache"] = float(np.abs(a - cache).max())
    out["base_train_vs_base_eval"] = float(np.abs(b - a).max())
    out["attn_impl"] = str(getattr(base.config, "_attn_implementation", None))
    lc = cfg["lora"]
    pol = get_peft_model(base, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                          target_modules=lc["target_modules"], task_type="CAUSAL_LM"))
    pol.eval(); c = lp(pol)
    pol.train(); d = lp(pol)
    with pol.disable_adapter():
        e = lp(pol)
    out["peft_eval_vs_base_eval"] = float(np.abs(c - a).max())
    out["peft_train_vs_base_eval"] = float(np.abs(d - a).max())
    out["peft_train_disabled_vs_peft_train"] = float(np.abs(e - d).max())
    out["lora_param_dtype"] = str(next(p for n, p in pol.named_parameters() if "lora_A" in n).dtype)
    return out


@app.local_entrypoint()
def main():
    import json

    print(json.dumps(debug_mode.remote(), indent=2))
