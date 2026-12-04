"""Prepare the training, held-out and generation sets from binarised UltraFeedback.

Run once per config:  python -m dpolc.data --config configs/base.yaml

Outputs (under ``paths.data``):
  train.parquet  N training pairs in their original (clean) orientation
  test.parquet   held-out pairs with unmodified labels
  gen.parquet    prompts used to measure generation length
  stats.json     counts, filters, and the length statistics the plan reports
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset

from .config import add_config_args, load_config, save_json
from .modeling import load_tokenizer


def prompt_token_count(tok, prompts: list[str]) -> list[int]:
    """Length of each prompt after the chat template, including the assistant header."""
    from .logprobs import prompt_text

    texts = [prompt_text(tok, p) for p in prompts]
    enc = tok(texts, add_special_tokens=False)
    return [len(x) for x in enc["input_ids"]]


def response_token_count(tok, responses: list[str]) -> list[int]:
    """Token length of each assistant reply (no special tokens). This is the length used everywhere."""
    enc = tok(responses, add_special_tokens=False)
    return [len(x) for x in enc["input_ids"]]


def _pairs_frame(split) -> pd.DataFrame:
    rows = []
    for r in split:
        rows.append({
            "prompt_id": r["prompt_id"],
            "prompt": r["prompt"],
            "chosen": r["chosen"][-1]["content"],
            "rejected": r["rejected"][-1]["content"],
            "score_chosen": float(r["score_chosen"]),
            "score_rejected": float(r["score_rejected"]),
        })
    return pd.DataFrame(rows)


def _filter_pairs(df: pd.DataFrame, tok, max_prompt: int, max_resp: int, drop_ties: bool) -> tuple[pd.DataFrame, dict]:
    stats = {"candidates": int(len(df))}
    if drop_ties:
        ties = df["score_chosen"] == df["score_rejected"]
        stats["dropped_ties"] = int(ties.sum())
        df = df[~ties]
    same = df["chosen"].str.strip() == df["rejected"].str.strip()
    stats["dropped_identical"] = int(same.sum())
    df = df[~same].copy()
    df["len_prompt"] = prompt_token_count(tok, df["prompt"].tolist())
    df["len_chosen"] = response_token_count(tok, df["chosen"].tolist())
    df["len_rejected"] = response_token_count(tok, df["rejected"].tolist())
    keep = (df["len_prompt"] <= max_prompt) & (df["len_chosen"] <= max_resp) & (df["len_rejected"] <= max_resp)
    keep &= (df["len_chosen"] > 0) & (df["len_rejected"] > 0)
    stats["dropped_length"] = int((~keep).sum())
    df = df[keep]
    stats["eligible"] = int(len(df))
    return df, stats


def length_stats(df: pd.DataFrame) -> dict:
    """Shares of pairs where the chosen response is longer / shorter / equal (in tokens)."""
    n = len(df)
    longer = int((df["len_chosen"] > df["len_rejected"]).sum())
    shorter = int((df["len_chosen"] < df["len_rejected"]).sum())
    return {
        "n": n,
        "p0_longer_wins": longer / n,
        "frac_E_shorter_wins": shorter / n,
        "frac_equal_length": (n - longer - shorter) / n,
        "mean_len_chosen": float(df["len_chosen"].mean()),
        "mean_len_rejected": float(df["len_rejected"].mean()),
    }


def prepare(cfg: dict) -> dict:
    dcfg = cfg["data"]
    out_dir = Path(cfg["paths"]["data"])
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(cfg["model_name"])
    rng = np.random.default_rng(dcfg["seed"])
    stats: dict = {"model_name": cfg["model_name"], "dataset": dcfg["dataset"]}

    # Training pairs: shuffle once, filter a generous prefix, keep the first n_train eligible.
    train_split = load_dataset(dcfg["dataset"], split=dcfg["train_split"])
    order = rng.permutation(len(train_split))
    n_train = dcfg["n_train"]
    take = min(len(order), max(4 * n_train, 2000))
    while True:
        cand = _pairs_frame(train_split.select(order[:take].tolist()))
        train, fstats = _filter_pairs(cand, tok, dcfg["max_prompt_tokens"],
                                      dcfg["max_response_tokens"], dcfg["drop_ties"])
        if len(train) >= n_train or take == len(order):
            break
        take = min(len(order), take * 2)
    if len(train) < n_train:
        raise RuntimeError(f"Only {len(train)} eligible training pairs, need {n_train}.")
    train = train.iloc[:n_train].reset_index(drop=True)
    train.insert(0, "idx", np.arange(len(train)))
    stats["train_filter"] = fstats
    stats["train"] = length_stats(train)

    # Held-out pairs: every eligible test pair (up to n_test), labels untouched.
    test_split = load_dataset(dcfg["dataset"], split=dcfg["test_split"])
    test, tstats = _filter_pairs(_pairs_frame(test_split), tok, dcfg["max_prompt_tokens"],
                                 dcfg["max_eval_response_tokens"], dcfg["drop_ties"])
    test = test.sample(frac=1.0, random_state=dcfg["seed"]).iloc[:dcfg["n_test"]].reset_index(drop=True)
    test.insert(0, "idx", np.arange(len(test)))
    train_prompts = set(train["prompt_id"])
    stats["test_filter"] = tstats
    stats["test"] = length_stats(test)
    stats["test_prompt_overlap_with_train"] = int(test["prompt_id"].isin(train_prompts).sum())

    # Generation prompts: from the held-out generation split, none shared with training.
    gen_split = load_dataset(dcfg["dataset"], split=dcfg["gen_split"])
    gen = pd.DataFrame({"prompt_id": gen_split["prompt_id"], "prompt": gen_split["prompt"]})
    gen = gen.drop_duplicates("prompt_id")
    gen = gen[~gen["prompt_id"].isin(train_prompts)].copy()
    gen["len_prompt"] = prompt_token_count(tok, gen["prompt"].tolist())
    gen = gen[gen["len_prompt"] <= dcfg["max_prompt_tokens"]]
    gen = gen.sample(frac=1.0, random_state=dcfg["seed"]).iloc[:dcfg["n_gen"]].reset_index(drop=True)
    gen.insert(0, "idx", np.arange(len(gen)))
    stats["gen"] = {"n": int(len(gen))}

    train.to_parquet(out_dir / "train.parquet")
    test.to_parquet(out_dir / "test.parquet")
    gen.to_parquet(out_dir / "gen.parquet")
    save_json(stats, out_dir / "stats.json")
    return stats


def load_split(cfg: dict, name: str) -> pd.DataFrame:
    return pd.read_parquet(Path(cfg["paths"]["data"]) / f"{name}.parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config, args.sets)
    stats = prepare(cfg)
    t = stats["train"]
    print(f"train: {t['n']} pairs | longer wins p0={t['p0_longer_wins']:.3f} | "
          f"shorter wins |E|/N={t['frac_E_shorter_wins']:.3f}")
    print(f"test: {stats['test']['n']} pairs | gen prompts: {stats['gen']['n']}")


if __name__ == "__main__":
    main()
