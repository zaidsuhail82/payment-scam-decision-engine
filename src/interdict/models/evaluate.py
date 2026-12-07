"""Evaluation metrics for rare-event detection with business weighting."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def at_alert_rate(y: np.ndarray, score: np.ndarray, amount: np.ndarray, rate: float) -> dict[str, float]:
    """Precision, recall and value recall when the top ``rate`` share of payments is alerted."""
    k = max(int(round(len(score) * rate)), 1)
    order = np.argsort(-score, kind="stable")[:k]
    alerted = np.zeros(len(score), dtype=bool)
    alerted[order] = True
    tp = float((alerted & (y == 1)).sum())
    pos = float(y.sum())
    value = float(amount[y == 1].sum())
    return {
        "alert_rate": rate,
        "precision": tp / k,
        "recall": tp / pos if pos else float("nan"),
        "value_recall": float(amount[alerted & (y == 1)].sum()) / value if value else float("nan"),
    }


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 20) -> float:
    """Equal-mass ECE. Equal-width bins put almost every payment in the first bin for rare events."""
    order = np.argsort(p)
    chunks = np.array_split(order, bins)
    total = len(p)
    return float(sum(abs(p[c].mean() - y[c].mean()) * len(c) / total for c in chunks if len(c)))


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 12) -> list[dict[str, float]]:
    """Reliability curve on log-spaced probability bins, which suits rare-event scores."""
    edges = np.concatenate([[0.0], np.logspace(-4, 0, bins)])
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if mask.sum() >= 20:
            out.append(
                {"predicted": float(p[mask].mean()), "observed": float(y[mask].mean()), "n": int(mask.sum())}
            )
    return out


def pr_curve(y: np.ndarray, score: np.ndarray, points: int = 101) -> list[dict[str, float]]:
    """Interpolated precision (the best precision at recall r or higher) on an even recall grid."""
    precision, recall, _ = precision_recall_curve(y, score)
    out = []
    for r in np.linspace(0, 1, points):
        attainable = precision[recall >= r]
        out.append({"recall": float(r), "precision": float(attainable.max()) if attainable.size else 0.0})
    return out


def day_block_bootstrap(
    y: np.ndarray, scores: dict[str, np.ndarray], days: np.ndarray, reps: int = 300, seed: int = 0
) -> dict[str, dict[str, float]]:
    """95% intervals for PR-AUC, resampling whole days to respect within-day dependence."""
    rng = np.random.default_rng(seed)
    unique_days = np.unique(days)
    index_by_day = {d: np.flatnonzero(days == d) for d in unique_days}
    samples: dict[str, list[float]] = {name: [] for name in scores}
    for _ in range(reps):
        chosen = rng.choice(unique_days, size=len(unique_days), replace=True)
        idx = np.concatenate([index_by_day[d] for d in chosen])
        if y[idx].sum() == 0:
            continue
        for name, s in scores.items():
            samples[name].append(average_precision_score(y[idx], s[idx]))
    return {
        name: {"low": float(np.percentile(v, 2.5)), "high": float(np.percentile(v, 97.5))}
        for name, v in samples.items()
    }


def summarise(
    y: np.ndarray, score: np.ndarray, amount: np.ndarray, calibrated: np.ndarray | None = None
) -> dict:
    out = {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "at_0_5pct": at_alert_rate(y, score, amount, 0.005),
        "at_1pct": at_alert_rate(y, score, amount, 0.01),
        "at_2pct": at_alert_rate(y, score, amount, 0.02),
    }
    if calibrated is not None:
        out["ece"] = expected_calibration_error(y, calibrated)
        out["brier"] = float(np.mean((calibrated - y) ** 2))
    return out
