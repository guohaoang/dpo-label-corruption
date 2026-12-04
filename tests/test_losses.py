import itertools

import torch

from dpolc.losses import margins, pair_loss


def test_cdpo_and_rdpo_reduce_to_dpo_at_zero_eps():
    m = torch.linspace(-5, 5, 41)
    dpo = pair_loss(m, "dpo")
    assert torch.allclose(pair_loss(m, "cdpo", 0.0), dpo)
    assert torch.allclose(pair_loss(m, "rdpo", 0.0), dpo)


def test_rdpo_is_unbiased_under_random_flips():
    # A flipped label negates the margin. With flip prob eps the expected rDPO loss on the
    # observed label must equal the clean DPO loss.
    m = torch.linspace(-4, 4, 33, dtype=torch.float64)
    for eps in (0.1, 0.2, 0.4):
        expected = (1 - eps) * pair_loss(m, "rdpo", eps) + eps * pair_loss(-m, "rdpo", eps)
        assert torch.allclose(expected, pair_loss(m, "dpo"), atol=1e-10)


def test_cdpo_is_dpo_on_expected_label():
    m = torch.tensor([-2.0, 0.0, 3.0])
    eps = 0.2
    manual = (1 - eps) * pair_loss(m, "dpo") + eps * pair_loss(-m, "dpo")
    assert torch.allclose(pair_loss(m, "cdpo", eps), manual)


def test_margin_definition():
    m = margins(torch.tensor([2.0]), torch.tensor([1.0]), torch.tensor([1.5]), torch.tensor([1.0]), 0.5)
    assert torch.allclose(m, torch.tensor([0.25]))


def test_rdpo_rejects_eps_half():
    import pytest
    with pytest.raises(ValueError):
        pair_loss(torch.zeros(1), "rdpo", 0.5)
