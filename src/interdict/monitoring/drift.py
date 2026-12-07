"""Population stability index (PSI) against a frozen reference window.

PSI compares the distribution of a feature in a recent window with its distribution in the window
the model was calibrated on. Common rules of thumb read PSI below 0.1 as stable, 0.1 to 0.25 as a
moderate shift and above 0.25 as a large shift. Missing values get their own bucket because a change
in missingness is itself a data quality signal.

PSI only sees inputs. A change in how scams look (concept drift) can leave every input distribution
unchanged because scams are a tiny share of traffic, so performance has to be tracked separately on
labelled outcomes as they mature.
"""

from __future__ import annotations

import numpy as np

SCORE_EDGES = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0]


def reference_bins(X: np.ndarray, features: list[str], n_bins: int = 10) -> dict[str, dict]:
    out: dict[str, dict] = {}
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    for j, name in enumerate(features):
        col = X[:, j]
        finite = col[~np.isnan(col)]
        edges = np.unique(np.quantile(finite, qs)) if finite.size else np.array([])
        out[name] = {"edges": edges.tolist(), "props": proportions(col, edges).tolist()}
    return out


def proportions(values: np.ndarray, edges: np.ndarray | list[float]) -> np.ndarray:
    edges = np.asarray(edges, dtype=float)
    nan = np.isnan(values)
    counts = np.bincount(np.digitize(values[~nan], edges, right=True), minlength=len(edges) + 1).astype(float)
    counts = np.append(counts, nan.sum())
    return counts / max(len(values), 1)


def psi(reference: np.ndarray | list[float], current: np.ndarray | list[float], eps: float = 1e-4) -> float:
    r = np.asarray(reference, dtype=float) + eps
    c = np.asarray(current, dtype=float) + eps
    r, c = r / r.sum(), c / c.sum()
    return float(np.sum((c - r) * np.log(c / r)))


def score_proportions(p: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(np.clip(p, 0, 1), bins=SCORE_EDGES)
    return counts / max(len(p), 1)
