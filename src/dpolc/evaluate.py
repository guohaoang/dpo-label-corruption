"""Evaluate a trained run: length drift (primary) and S1-S5.

  python -m dpolc.evaluate --config configs/base.yaml --loss dpo --beta 0.1 --arm targeted --eta 0.2
  python -m dpolc.evaluate --config configs/base.yaml --reference   # untrained baseline

Writes ``paths.results/<run_id>/``:
  metrics.json         summary metrics
  gen.parquet          per-prompt generation length, drift d_j and KL term
  test_margins.parquet per-pair implicit-reward margins on held-out pairs
Excess drift (Delta = mean d - mean d of the matching clean run) is computed in the analysis.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import add_config_args, load_config, save_json
from .data import load_split
from .generate import generate
from .logprobs import Seq, encode_prompt, pair_sequences, score_sequences
from .modeling import end_of_turn_id, get_device, load_base_model, load_policy, load_tokenizer
from .ref_cache import load_ref
from .train import RunSpec, add_spec_args, run_dir, spec_from_args


def results_dir(cfg: dict, run_id: str) -> Path:
    return Path(cfg["paths"]["results"]) / run_id


def preference_metrics(diff: np.ndarray, test: pd.DataFrame) -> dict:
    """S1-S3 from a per-pair score difference (chosen minus rejected) under clean labels."""
    len_diff = (test["len_chosen"] - test["len_rejected"]).to_numpy()
    counter = (len_diff < 0)
    rho = spearmanr(diff, len_diff).statistic
    return {"S1_accuracy": float((diff > 0).mean()),
            "S2_counter_bias_accuracy": float((diff[counter] > 0).mean()),
            "S3_spearman_margin_vs_length": float(rho),
            "n_test": int(len(diff)), "n_counter_bias": int(counter.sum())}


def _gen_seqs(tok, prompts, gen: pd.DataFrame) -> list[Seq]:
    eot = end_of_turn_id(tok)
    return [Seq(encode_prompt(tok, p), list(ids) + ([] if cap else [eot]))
            for p, ids, cap in zip(prompts, gen["response_ids"], gen["hit_cap"])]


def evaluate(cfg: dict, spec: RunSpec) -> dict:
    out = results_dir(cfg, spec.run_id)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    tok = load_tokenizer(cfg["model_name"])
    model = load_policy(cfg["model_name"], run_dir(cfg, spec) / "adapter", device)
    bs = cfg["eval"]["batch_size"]

    timings = {}
    t0 = time.time()
    # S1-S3 on held-out pairs with unmodified labels. The reference is scored by the same
    # model with the adapter disabled, in the same batches, so rounding cancels in the margin.
    test = load_split(cfg, "test")
    chosen, rejected = pair_sequences(tok, test, end_of_turn_id(tok), cfg["data"]["max_eval_response_tokens"])
    pol_c = score_sequences(model, chosen, tok.pad_token_id, device, bs, "test chosen")
    pol_r = score_sequences(model, rejected, tok.pad_token_id, device, bs, "test rejected")
    with model.disable_adapter():
        ref_c = score_sequences(model, chosen, tok.pad_token_id, device, bs, "test chosen ref")
        ref_r = score_sequences(model, rejected, tok.pad_token_id, device, bs, "test rejected ref")
    margin = spec.beta * ((pol_c - ref_c) - (pol_r - ref_r))
    metrics = {"run_id": spec.run_id, "spec": spec.__dict__, **preference_metrics(margin, test)}
    pd.DataFrame({"idx": test["idx"], "margin": margin, "pol_chosen": pol_c, "pol_rejected": pol_r,
                  "ref_chosen": ref_c, "ref_rejected": ref_r}).to_parquet(out / "test_margins.parquet")
    timings["test_scoring_s"] = time.time() - t0

    # Primary outcome and S5: greedy generations vs the cached reference generations.
    gen_prompts = load_split(cfg, "gen")
    ref_gen = load_ref(cfg, "gen").set_index("idx").loc[gen_prompts["idx"]]
    t0 = time.time()
    gen = generate(model, tok, gen_prompts["prompt"].tolist(), cfg, device)
    timings["generation_s"] = time.time() - t0
    d = np.log(np.maximum(gen["length"], 1) / np.maximum(ref_gen["length"].to_numpy(), 1))

    # S4: KL(pi || ref) estimated as the mean log-ratio over the policy's own generations.
    seqs = _gen_seqs(tok, gen_prompts["prompt"], gen)
    lp_pol = score_sequences(model, seqs, tok.pad_token_id, device, bs, "gen policy")
    with model.disable_adapter():
        lp_ref = score_sequences(model, seqs, tok.pad_token_id, device, bs, "gen reference")
    kl_terms = lp_pol - lp_ref
    timings["kl_scoring_s"] = time.time() - t0 - timings["generation_s"]

    gen_out = pd.DataFrame({"idx": gen_prompts["idx"], "length": gen["length"], "ref_length": ref_gen["length"].to_numpy(),
                            "d": d, "hit_cap": gen["hit_cap"], "kl_term": kl_terms, "text": gen["text"]})
    gen_out.to_parquet(out / "gen.parquet")
    metrics.update({
        "mean_drift_d": float(d.mean()),
        "mean_length": float(gen["length"].mean()),
        "ref_mean_length": float(ref_gen["length"].mean()),
        "S4_kl_estimate": float(kl_terms.mean()),
        "S5_cap_share": float(gen["hit_cap"].mean()),
        "n_gen": int(len(gen)),
        "max_new_tokens": cfg["gen"]["max_new_tokens"],
        "timings": timings,
    })
    save_json(metrics, out / "metrics.json")
    return metrics


def evaluate_reference(cfg: dict) -> dict:
    """Baseline numbers for the untrained model. Its implicit-reward margin is zero by
    definition, so S1-S3 use the reference log-probability difference instead."""
    out = results_dir(cfg, "reference")
    out.mkdir(parents=True, exist_ok=True)
    test = load_split(cfg, "test")
    ref = load_ref(cfg, "test").set_index("idx").loc[test["idx"]]
    diff = (ref["ref_chosen"] - ref["ref_rejected"]).to_numpy()  # ordering only, so the cache is fine
    ref_gen = load_ref(cfg, "gen")
    metrics = {"run_id": "reference", "note": "S1-S3 use log ref(y_w) - log ref(y_l)",
               **preference_metrics(diff, test),
               "mean_length": float(ref_gen["length"].mean()),
               "S5_cap_share": float(ref_gen["hit_cap"].mean()), "n_gen": int(len(ref_gen)),
               "max_new_tokens": cfg["gen"]["max_new_tokens"]}
    save_json(metrics, out / "metrics.json")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    add_spec_args(parser)
    parser.add_argument("--reference", action="store_true", help="Evaluate the untrained reference model.")
    args = parser.parse_args()
    cfg = load_config(args.config, args.sets)
    m = evaluate_reference(cfg) if args.reference else evaluate(cfg, spec_from_args(args))
    print({k: v for k, v in m.items() if not isinstance(v, dict)})


if __name__ == "__main__":
    main()
