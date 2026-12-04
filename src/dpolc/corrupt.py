"""Build the label-flip masks for the random and length-targeted arms.

Run once after data preparation:  python -m dpolc.corrupt --config configs/base.yaml

For each arm the masks are nested: the pairs flipped at a lower eta are a subset of
those flipped at a higher eta. Each mask on its own is still a uniformly random subset
of the required size, as the plan specifies:
  random arm    uniform over all N pairs
  targeted arm  uniform over E = {i : |y_w| < |y_l|}, so every flip makes the longer response win

Output: ``paths.data/masks.npz`` (boolean arrays keyed ``random_0.10`` etc.) and
``paths.data/masks.json`` (effective eta levels and the longer-wins shares p0 and p_eta).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from .config import add_config_args, load_config, load_json, save_json
from .data import load_split

ARMS = ("random", "targeted")


def eta_key(arm: str, eta: float) -> str:
    return f"{arm}_{eta:.2f}"


def effective_etas(etas: list[float], frac_e: float) -> list[float]:
    """Apply the pre-registered rule: if the top level exceeds |E|/N, it becomes the
    largest multiple of 0.05 not above |E|/N (in both arms)."""
    etas = sorted(float(e) for e in etas)
    if etas[-1] > frac_e:
        etas[-1] = math.floor(frac_e / 0.05 + 1e-9) * 0.05
        etas[-1] = round(etas[-1], 2)
    if any(e > frac_e for e in etas) or len(set(etas)) != len(etas) or etas[-1] <= 0:
        raise ValueError(f"Eta levels {etas} are not feasible with |E|/N = {frac_e:.3f}.")
    return etas


def nested_masks(pool: np.ndarray, n_total: int, etas: list[float], rng: np.random.Generator) -> dict[float, np.ndarray]:
    """Shuffle ``pool`` once and flip its first round(eta * n_total) members for each eta."""
    order = rng.permutation(pool)
    masks = {}
    for eta in etas:
        k = int(round(eta * n_total))
        if k > len(pool):
            raise ValueError(f"Need {k} flips but the pool has only {len(pool)} pairs.")
        m = np.zeros(n_total, dtype=bool)
        m[order[:k]] = True
        masks[eta] = m
    return masks


def longer_wins_share(len_w: np.ndarray, len_l: np.ndarray, flip: np.ndarray) -> float:
    """Share of pairs whose (possibly flipped) winner is the strictly longer response."""
    w = np.where(flip, len_l, len_w)
    l = np.where(flip, len_w, len_l)
    return float((w > l).mean())


def build_masks(len_chosen: np.ndarray, len_rejected: np.ndarray, etas: list[float], seed: int):
    n = len(len_chosen)
    E = np.flatnonzero(len_chosen < len_rejected)
    frac_e = len(E) / n
    etas = effective_etas(etas, frac_e)
    rng = np.random.default_rng(seed)
    pools = {"random": np.arange(n), "targeted": E}
    masks, meta = {}, {"n": n, "frac_E": frac_e, "etas": etas,
                       "p0_longer_wins": longer_wins_share(len_chosen, len_rejected, np.zeros(n, bool)),
                       "longer_wins": {}}
    for arm in ARMS:
        for eta, m in nested_masks(pools[arm], n, etas, rng).items():
            key = eta_key(arm, eta)
            masks[key] = m
            meta["longer_wins"][key] = longer_wins_share(len_chosen, len_rejected, m)
    return masks, meta


def load_masks(cfg: dict) -> tuple[dict[str, np.ndarray], dict]:
    d = Path(cfg["paths"]["data"])
    with np.load(d / "masks.npz") as z:
        masks = {k: z[k] for k in z.files}
    return masks, load_json(d / "masks.json")


def get_flip(cfg: dict, arm: str, eta: float) -> np.ndarray:
    """Flip mask for one condition; the clean arm flips nothing."""
    masks, meta = load_masks(cfg)
    if arm == "clean" or eta == 0:
        return np.zeros(meta["n"], dtype=bool)
    return masks[eta_key(arm, eta)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config, args.sets)
    train = load_split(cfg, "train")
    masks, meta = build_masks(train["len_chosen"].to_numpy(), train["len_rejected"].to_numpy(),
                              cfg["corruption"]["etas"], cfg["corruption"]["seed"])
    d = Path(cfg["paths"]["data"])
    np.savez_compressed(d / "masks.npz", **masks)
    save_json(meta, d / "masks.json")
    print(f"N={meta['n']}  |E|/N={meta['frac_E']:.3f}  p0={meta['p0_longer_wins']:.3f}  etas={meta['etas']}")
    for k, v in meta["longer_wins"].items():
        print(f"  {k}: longer wins {v:.3f}")


if __name__ == "__main__":
    main()
