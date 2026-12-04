"""DPO, conservative DPO (cDPO) and robust DPO (rDPO), written as functions of the margin.

The margin of pair i is
    m_i = beta * [(log pi(y_w) - log ref(y_w)) - (log pi(y_l) - log ref(y_l))]
and with l(z) = -log sigmoid(z):
    DPO   l(m)                                       (Rafailov et al., 2023)
    cDPO  (1 - eps) l(m) + eps l(-m)                 (Mitchell, 2023; label smoothing)
    rDPO  [(1 - eps) l(m) - eps l(-m)] / (1 - 2 eps) (Chowdhury et al., 2024)
rDPO is unbiased: its expectation over labels flipped with probability eps equals the clean DPO loss.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

LOSSES = ("dpo", "cdpo", "rdpo")


def margins(pol_w: torch.Tensor, pol_l: torch.Tensor, ref_w: torch.Tensor, ref_l: torch.Tensor,
            beta: float) -> torch.Tensor:
    return beta * ((pol_w - ref_w) - (pol_l - ref_l))


def pair_loss(m: torch.Tensor, loss: str, eps: float = 0.0) -> torch.Tensor:
    """Per-pair loss from margins ``m``. ``eps`` is the assumed flip rate (cDPO, rDPO)."""
    lpos = -F.logsigmoid(m)
    if loss == "dpo":
        return lpos
    lneg = -F.logsigmoid(-m)
    if loss == "cdpo":
        return (1 - eps) * lpos + eps * lneg
    if loss == "rdpo":
        if not 0 <= eps < 0.5:
            raise ValueError("rDPO needs 0 <= eps < 0.5")
        return ((1 - eps) * lpos - eps * lneg) / (1 - 2 * eps)
    raise ValueError(f"Unknown loss {loss!r}; choose from {LOSSES}")
