"""A points-based rule set of the kind many fraud teams run before they adopt models.

It is the baseline the models have to beat. The weights are hand-set, not learned.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

RULES: tuple[tuple[str, int], ...] = (
    ("New payee and amount over £1,000", 30),
    ("New payee and Confirmation of Payee mismatch", 20),
    ("Phone call active during session", 25),
    ("Remote access software detected", 25),
    ("More than half the balance sent", 15),
    ("Reference mentions a safe account, crypto or a fee", 15),
    ("Two or more new payees in 7 days", 10),
    ("Unrecognised device", 10),
    ("Amount far above the customer's usual", 10),
)


def rule_hits(X: pd.DataFrame) -> np.ndarray:
    new = X["is_new_payee"].to_numpy() > 0
    hits = np.column_stack(
        [
            new & (X["amount_log"].to_numpy() > math.log1p(1000)),
            new & (X["cop_no_match"].to_numpy() > 0),
            X["active_call"].to_numpy() > 0,
            X["remote_access"].to_numpy() > 0,
            X["amount_to_balance"].to_numpy() > 0.5,
            (X["ref_safe"].to_numpy() + X["ref_crypto"].to_numpy() + X["ref_fee"].to_numpy()) > 0,
            X["cust_new_payees_7d"].to_numpy() >= 2,
            X["device_known"].to_numpy() < 1,
            np.nan_to_num(X["cust_amount_z"].to_numpy(), nan=0.0) > 3,
        ]
    )
    return hits


def rules_score(X: pd.DataFrame) -> np.ndarray:
    weights = np.array([w for _, w in RULES], dtype=float)
    points = rule_hits(X).astype(float) @ weights
    # Small tie-breaker on amount so the ranking is not made of large blocks of ties.
    return np.clip(points / 100.0, 0, 1) + 1e-4 * X["amount_log"].to_numpy()
