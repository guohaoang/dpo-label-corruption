import numpy as np

from dpolc.analysis.common import boot_indices, holm, paired_bootstrap
from dpolc.grid import grid


def test_grid_matches_plan():
    runs = grid([0.1, 0.2, 0.4])
    assert len(runs) == 51
    assert {t: sum(r.tier == t for r in runs) for t in (1, 2, 3, 5)} == {1: 11, 2: 14, 3: 22, 5: 4}
    assert {b: sum(r.block == b for r in runs) for b in "ABC"} == {"A": 21, "B": 14, "C": 12}
    assert len({r.spec.run_id for r in runs}) == 51
    x = [r.spec for r in runs if r.tier == 5]
    assert {s.run_id for s in x} == {"cdpo_b0.1_clean_e0.00_s0_eps0.20", "cdpo_b0.1_clean_e0.00_s0_eps0.40",
                                     "rdpo_b0.1_random_e0.40_s0_lr0.2", "rdpo_b0.1_targeted_e0.40_s0_lr0.2"}
    assert [s.eps for s in x] == [0.2, 0.4, 0.4, 0.4]
    assert sum(r.alias_of is not None for r in runs) == 2


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == [True, False, False]
    assert holm([0.001, 0.01, 0.02]) == [True, True, True]


def test_bootstrap_detects_shift_and_null():
    rng = np.random.default_rng(0)
    idx = boot_indices(500, 2000)
    assert paired_bootstrap(rng.normal(0.3, 1, 500), idx)["ci_low"] > 0
    r = paired_bootstrap(rng.normal(0, 1, 500), idx)
    assert r["ci_low"] < 0 < r["ci_high"]


def test_shards_partition_the_trainable_runs():
    from dpolc.grid import parse_shard, shard
    runs = grid([0.1, 0.2, 0.4])
    trainable = {r.spec.run_id for r in runs if not r.alias_of}
    for n in (1, 2, 3, 4, 8):
        parts = [shard(runs, i, n) for i in range(1, n + 1)]
        ids = [r.spec.run_id for p in parts for r in p]
        assert len(ids) == len(set(ids)) == len(trainable) == 49
        assert set(ids) == trainable
        assert max(map(len, parts)) - min(map(len, parts)) <= 1
    assert parse_shard("2/4") == (2, 4)
    import pytest
    for bad in ("0/4", "5/4", "x"):
        with pytest.raises(ValueError):
            parse_shard(bad)
