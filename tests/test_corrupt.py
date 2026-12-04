import numpy as np
import pytest

from dpolc.corrupt import build_masks, effective_etas, eta_key, longer_wins_share


def _lengths(n=1000, seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(1, 500, n), rng.integers(1, 500, n)


def test_exact_counts_pools_and_nesting():
    lc, lr = _lengths()
    masks, meta = build_masks(lc, lr, [0.1, 0.2, 0.4], seed=0)
    E = lc < lr
    etas = meta["etas"]
    for arm in ("random", "targeted"):
        prev = np.zeros(len(lc), bool)
        for eta in etas:
            m = masks[eta_key(arm, eta)]
            assert m.sum() == round(eta * len(lc))
            assert np.all(m[prev]), "masks must be nested"
            prev = m
    for eta in etas:
        t = masks[eta_key("targeted", eta)]
        assert np.all(E[t]), "targeted flips only come from E"
        # every targeted flip makes the longer response win
        assert longer_wins_share(lc, lr, t) == pytest.approx(meta["p0_longer_wins"] + eta, abs=1e-12)


def test_top_level_rule():
    assert effective_etas([0.1, 0.2, 0.4], 0.37) == [0.1, 0.2, 0.35]
    assert effective_etas([0.1, 0.2, 0.4], 0.45) == [0.1, 0.2, 0.4]
    with pytest.raises(ValueError):
        effective_etas([0.1, 0.2, 0.4], 0.15)


def test_masks_are_deterministic():
    lc, lr = _lengths()
    a, _ = build_masks(lc, lr, [0.1, 0.2, 0.4], seed=3)
    b, _ = build_masks(lc, lr, [0.1, 0.2, 0.4], seed=3)
    assert all(np.array_equal(a[k], b[k]) for k in a)
