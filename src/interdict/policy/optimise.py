"""Fit the policy on the calibration window and compare it with simpler policies."""

from __future__ import annotations

import numpy as np

from .conformal import calibrate_floor
from .costs import PolicyConfig, expected_costs, realised_costs
from .decide import PolicyState, decide


def holds_per_day(
    cfg: PolicyConfig,
    p: np.ndarray,
    pi: np.ndarray,
    amount: np.ndarray,
    vulnerable: np.ndarray,
    n_days: int,
    shadow: float,
) -> float:
    actions = expected_costs(cfg, p, pi, amount, vulnerable, shadow).argmin(axis=1)
    return float((actions == 2).sum()) / n_days


def fit_shadow_price(
    cfg: PolicyConfig, p: np.ndarray, pi: np.ndarray, amount: np.ndarray, vulnerable: np.ndarray, n_days: int
) -> float:
    """Smallest extra cost per hold that keeps average holds per day within analyst capacity.

    This is the Lagrange multiplier of the capacity constraint: holds go to the payments where a
    hold saves the most expected cost compared with the next best action.
    """
    target = cfg.holds_per_day
    if holds_per_day(cfg, p, pi, amount, vulnerable, n_days, 0.0) <= target:
        return 0.0
    lo, hi = 0.0, 1.0
    while holds_per_day(cfg, p, pi, amount, vulnerable, n_days, hi) > target and hi < 1e7:
        hi *= 2.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if holds_per_day(cfg, p, pi, amount, vulnerable, n_days, mid) > target:
            lo = mid
        else:
            hi = mid
    return hi


def fit_policy(
    cfg: PolicyConfig,
    p: np.ndarray,
    pi: np.ndarray,
    amount: np.ndarray,
    vulnerable: np.ndarray,
    is_scam: np.ndarray,
    n_days: int,
) -> tuple[PolicyState, dict]:
    shadow = fit_shadow_price(cfg, p, pi, amount, vulnerable, n_days)
    actions = expected_costs(cfg, p, pi, amount, vulnerable, shadow).argmin(axis=1)
    scam = is_scam.astype(bool)
    rc = calibrate_floor(p[scam], actions[scam] == 0, cfg.alpha)
    state = PolicyState(config=cfg, hold_shadow_price=shadow, risk_floor=rc.threshold)
    info = {
        "hold_shadow_price": shadow,
        "risk_floor": rc.threshold,
        "alpha": rc.alpha,
        "calibration_scams": rc.n_calibration,
        "calibration_miss_rate": rc.empirical_risk,
    }
    return state, info


def threshold_actions(score: np.ndarray, hold_threshold: float, warn_threshold: float) -> np.ndarray:
    return np.where(score >= hold_threshold, 2, np.where(score >= warn_threshold, 1, 0))


def matched_thresholds(
    score_cal: np.ndarray, n_days: int, holds_per_day: float, warn_rate: float
) -> tuple[float, float]:
    """Thresholds that give the same hold volume and warn rate as the cost policy on calibration data."""
    ordered = np.sort(score_cal)[::-1]
    k_hold = max(int(round(holds_per_day * n_days)), 1)
    k_warn = k_hold + int(round(warn_rate * len(score_cal)))
    hold_t = float(ordered[min(k_hold, len(ordered)) - 1])
    warn_t = float(ordered[min(k_warn, len(ordered)) - 1])
    return hold_t, min(warn_t, hold_t)


def apply_daily_cap(actions: np.ndarray, day: np.ndarray, cap: int) -> tuple[np.ndarray, int]:
    """Enforce the hard daily limit the service applies: holds beyond capacity, in time order, become
    warnings. ``actions`` and ``day`` must be in time order."""
    out = actions.copy()
    downgraded = 0
    for d in np.unique(day):
        idx = np.flatnonzero((day == d) & (out == 2))
        if len(idx) > cap:
            out[idx[cap:]] = 1
            downgraded += len(idx) - cap
    return out, downgraded


def policy_metrics(
    cfg: PolicyConfig,
    actions: np.ndarray,
    is_scam: np.ndarray,
    typology_index: np.ndarray,
    amount: np.ndarray,
    vulnerable: np.ndarray,
    n_days: int,
) -> dict[str, float]:
    scam = is_scam.astype(bool)
    cost = realised_costs(cfg, actions, is_scam, typology_index, amount, vulnerable)
    baseline = realised_costs(cfg, np.zeros_like(actions), is_scam, typology_index, amount, vulnerable)
    held = actions == 2
    return {
        "cost": float(cost.sum()),
        "cost_per_10k_payments": float(cost.sum() / len(cost) * 10_000),
        "cost_avoided": float(baseline.sum() - cost.sum()),
        "holds_per_day": float(held.sum() / n_days),
        "warns_per_day": float((actions == 1).sum() / n_days),
        "hold_precision": float(scam[held].mean()) if held.any() else 0.0,
        "scams_held": float((scam & held).sum() / max(scam.sum(), 1)),
        "scams_warned": float((scam & (actions == 1)).sum() / max(scam.sum(), 1)),
        "scams_no_intervention": float((scam & (actions == 0)).sum() / max(scam.sum(), 1)),
        "scam_value_no_intervention": float(
            amount[scam & (actions == 0)].sum() / max(amount[scam].sum(), 1.0)
        ),
        "genuine_held_per_day": float((held & ~scam).sum() / n_days),
    }


def compare_policies(
    state: PolicyState,
    cal: dict[str, np.ndarray],
    test: dict[str, np.ndarray],
    n_cal_days: int,
    n_test_days: int,
) -> dict[str, dict]:
    """Cost policy versus threshold policies given the same hold volume and warn rate on calibration data.

    Every policy is then run on the test window under the same hard daily hold limit as the service.
    """
    cfg = state.config
    cal_actions, _, _ = decide(state, cal["p"], cal["pi"], cal["amount"], cal["vulnerable"])
    cal_holds = float((cal_actions == 2).sum() / n_cal_days)
    cal_warn_rate = float((cal_actions == 1).mean())
    out: dict[str, dict] = {}

    def record(name: str, actions: np.ndarray, description: str) -> None:
        capped, downgraded = (
            apply_daily_cap(actions, test["day"], cfg.holds_per_day) if "day" in test else (actions, 0)
        )
        out[name] = {
            "description": description,
            **policy_metrics(
                cfg,
                capped,
                test["is_scam"],
                test["typology_index"],
                test["amount"],
                test["vulnerable"],
                n_test_days,
            ),
            "holds_over_capacity_per_day": downgraded / n_test_days,
        }

    record("no_intervention", np.zeros(len(test["p"]), dtype=int), "Every payment is allowed.")
    for name, key, desc in (
        (
            "rules_thresholds",
            "rules",
            "Rule points ranked, with the same hold volume and warn rate as the cost policy.",
        ),
        ("model_thresholds", "p", "Calibrated probability ranked, with the same hold volume and warn rate."),
    ):
        hold_t, warn_t = matched_thresholds(cal[key], n_cal_days, cal_holds, cal_warn_rate)
        record(name, threshold_actions(test[key], hold_t, warn_t), desc)
    test_actions, _, _ = decide(state, test["p"], test["pi"], test["amount"], test["vulnerable"])
    record(
        "cost_policy",
        test_actions,
        "Expected-cost decision per payment with a capacity price on holds and a conformal risk floor.",
    )
    return out
