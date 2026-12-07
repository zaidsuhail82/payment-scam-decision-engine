"""Conformal risk control for the share of scam payments that receive no intervention.

Following Angelopoulos, Bates, Fisch, Lei and Schuster, "Conformal Risk Control" (ICLR 2024): for a
loss l_i(lam) in [0, B] that is non-decreasing in lam, choose

    lam_hat = sup { lam : n/(n+1) * R_n(lam) + B/(n+1) <= alpha }

on n calibration examples. If the calibration examples and the next example are exchangeable,
E[l_{n+1}(lam_hat)] <= alpha.

Here the examples are scam payments in the calibration window and the loss is 1 when a payment
would be allowed with no intervention: the cost policy chose ALLOW and its calibrated probability is
below the floor lam. Any payment at or above the floor gets at least a warning, so the guarantee
bounds the expected share of scam payments that pass with no intervention at all.

The guarantee is marginal over scam payments and relies on exchangeability. It does not hold under
concept drift, which is why monitoring tracks the realised miss rate per week once labels mature.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RiskControlResult:
    threshold: float
    alpha: float
    n_calibration: int
    empirical_risk: float


def miss_loss(p: np.ndarray, cost_allows: np.ndarray, lam: float) -> np.ndarray:
    return (cost_allows & (p < lam)).astype(float)


def calibrate_floor(
    p_scam: np.ndarray, cost_allows: np.ndarray, alpha: float, bound: float = 1.0
) -> RiskControlResult:
    """Largest probability floor ``lam`` that satisfies the conformal risk control condition."""
    n = len(p_scam)
    if n == 0:
        raise ValueError("conformal risk control needs at least one calibration scam payment")
    if bound / (n + 1) > alpha:
        raise ValueError(f"alpha={alpha} is unattainable with {n} calibration examples")
    # Candidate thresholds: just above each calibration probability, plus 0 and 1.
    candidates = np.unique(np.concatenate([[0.0], np.nextafter(p_scam, 1.0), [1.0]]))
    best = 0.0
    risk_at_best = float(miss_loss(p_scam, cost_allows, 0.0).mean())
    for lam in candidates:  # risk is non-decreasing in lam, so stop at the first violation
        risk = float(miss_loss(p_scam, cost_allows, lam).mean())
        if n / (n + 1) * risk + bound / (n + 1) <= alpha:
            best, risk_at_best = float(lam), risk
        else:
            break
    return RiskControlResult(threshold=best, alpha=alpha, n_calibration=n, empirical_risk=risk_at_best)
