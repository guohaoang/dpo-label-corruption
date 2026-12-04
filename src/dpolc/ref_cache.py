"""Reference-policy quantities computed once and shared by every run.

  ref_train.parquet  log ref(y) for each training pair's chosen and rejected response
  ref_test.parquet   the same for held-out pairs
  ref_gen.parquet    greedy reference generations for the generation prompts (lengths for drift)

Label corruption only changes which response is called "chosen", never a response's
reference log-probability, so one pass serves all runs.

Run:  python -m dpolc.ref_cache --config configs/base.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import add_config_args, load_config, load_json, save_json
from .data import load_split
from .logprobs import pair_sequences, score_sequences
from .modeling import end_of_turn_id, get_device, load_base_model, load_tokenizer


def score_pairs(model, tok, df, cfg, device, max_resp, desc) -> pd.DataFrame:
    eot = end_of_turn_id(tok)
    chosen, rejected = pair_sequences(tok, df, eot, max_resp)
    bs = cfg["eval"]["batch_size"]
    return pd.DataFrame({
        "idx": df["idx"].to_numpy(),
        "ref_chosen": score_sequences(model, chosen, tok.pad_token_id, device, bs, f"{desc} chosen"),
        "ref_rejected": score_sequences(model, rejected, tok.pad_token_id, device, bs, f"{desc} rejected"),
    })


def build(cfg: dict, force: bool = False) -> None:
    from .generate import generate

    cache = Path(cfg["paths"]["cache"])
    cache.mkdir(parents=True, exist_ok=True)
    device = get_device()
    tok = load_tokenizer(cfg["model_name"])
    model = load_base_model(cfg["model_name"], device)
    model.eval()
    dcfg = cfg["data"]
    for name, max_resp in (("train", dcfg["max_response_tokens"]), ("test", dcfg["max_eval_response_tokens"])):
        path = cache / f"ref_{name}.parquet"
        if path.exists() and not force:
            continue
        score_pairs(model, tok, load_split(cfg, name), cfg, device, max_resp, name).to_parquet(path)
    path = cache / "ref_gen.parquet"
    stats_path = cache / "ref_gen_stats.json"
    cap = cfg["gen"]["max_new_tokens"]
    stale = not stats_path.exists() or load_json(stats_path).get("max_new_tokens") != cap
    if force or not path.exists() or stale:
        gen = load_split(cfg, "gen")
        out = generate(model, tok, gen["prompt"].tolist(), cfg, device)
        out.insert(0, "idx", gen["idx"].to_numpy())
        out.to_parquet(path)
        save_json({"cap_share": float(out["hit_cap"].mean()), "mean_len": float(out["length"].mean()),
                   "max_new_tokens": cap}, stats_path)


def load_ref(cfg: dict, name: str) -> pd.DataFrame:
    return pd.read_parquet(Path(cfg["paths"]["cache"]) / f"ref_{name}.parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--force", action="store_true", help="Recompute even if cached files exist.")
    args = parser.parse_args()
    build(load_config(args.config, args.sets), force=args.force)


if __name__ == "__main__":
    main()
