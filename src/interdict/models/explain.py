"""Turn LightGBM contributions into reason codes an analyst can read.

LightGBM's ``pred_contrib`` returns exact TreeSHAP values in log-odds space. The isotonic
calibration applied afterwards is monotone, so the contributions explain the ranking that drives
the decision. Related features (time of day, the Confirmation of Payee result, reference keywords)
are summed into one reason so the explanation reads as one fact each.
"""

from __future__ import annotations

import math

import numpy as np

from ..features.schema import FEATURE_LABELS, FEATURES
from ..sim.typologies import AGE_BANDS

GROUPS: dict[str, tuple[str, ...]] = {
    "time_of_day": ("hour_sin", "hour_cos"),
    "cop": ("cop_match", "cop_close_match", "cop_no_match", "cop_unavailable"),
    "reference": (
        "ref_safe",
        "ref_investment",
        "ref_crypto",
        "ref_fee",
        "ref_goods",
        "ref_personal",
        "ref_empty",
    ),
}
GROUP_LABELS = {
    "time_of_day": "Time of day",
    "cop": "Confirmation of Payee result",
    "reference": "Payment reference",
}
_GROUPED = {f: g for g, members in GROUPS.items() for f in members}
# A missing value usually means "this has never happened", which reads better as its own label.
MISSING_LABELS = {
    "pair_days_since_first": "New payee",
    "pair_escalation": "New payee",
    "payee_first_seen_days": "Account new to our customers",
    "payee_first_payer_share_7d": "No recent payments into this account",
    "payee_confidence": "No payee confidence score",
    "cust_amount_z": "Little payment history",
    "cust_amount_to_max": "Little payment history",
    "cust_days_since_last": "First payment on record",
    "payee_added_minutes_log": "Existing payee",
}


def _money(v: float) -> str:
    return f"£{v:,.2f}" if v < 1000 else f"£{v:,.0f}"


def describe(feature: str, values: dict[str, float], reference: str = "") -> str:
    """A factual sentence about a feature value."""
    v = values.get(feature, float("nan"))
    if feature == "time_of_day":
        angle = math.atan2(values["hour_sin"], values["hour_cos"]) % (2 * math.pi)
        hours = angle / (2 * math.pi) * 24
        return f"Made at {int(hours):02d}:{int((hours % 1) * 60):02d} UTC"
    if feature == "cop":
        if values["is_new_payee"] < 1 and not any(values[f] for f in GROUPS["cop"]):
            return "No Confirmation of Payee result on record for this payee"
        for f, text in (
            ("cop_match", "match"),
            ("cop_close_match", "close match"),
            ("cop_no_match", "no match"),
            ("cop_unavailable", "check unavailable"),
        ):
            if values[f] > 0:
                return f"Confirmation of Payee: {text}"
        return "No Confirmation of Payee result"
    if feature == "reference":
        return f'Reference "{reference}"' if reference else "No payment reference"
    if isinstance(v, float) and math.isnan(v):
        missing = {
            "cust_amount_z": "Not enough payment history to compare the amount",
            "cust_amount_to_max": "No earlier payments to compare with",
            "cust_days_since_last": "First payment on record for this customer",
            "payee_confidence": "No external confidence score for this payee",
            "payee_first_seen_days": "No customer of ours has paid this account before",
            "payee_first_payer_share_7d": "No recent incoming payments to this account",
            "pair_escalation": "First payment to this payee",
            "pair_days_since_first": "First payment to this payee",
            "payee_added_minutes_log": "Existing payee",
        }
        return missing.get(feature, f"{FEATURE_LABELS.get(feature, feature)}: not available")
    binary = {
        "is_new_payee": ("First payment to this payee", "Payee has been paid before"),
        "is_weekend": ("Made at the weekend", "Made on a weekday"),
        "channel_web": ("Made on the website", "Made in the mobile app"),
        "device_known": ("Recognised device", "Unrecognised device"),
        "active_call": ("Phone call active during the session", "No phone call during the session"),
        "remote_access": ("Remote access software detected", "No remote access software"),
        "cust_vulnerable": ("Customer is flagged as vulnerable", "Customer is not flagged as vulnerable"),
    }
    if feature in binary:
        return binary[feature][0] if v >= 0.5 else binary[feature][1]
    formats = {
        "amount_log": lambda x: f"Amount {_money(math.expm1(x))}",
        "amount_to_balance": lambda x: f"{x:.0%} of the available balance",
        "payee_added_minutes_log": lambda x: f"Payee added {math.expm1(x):.0f} minutes before paying",
        "session_seconds_log": lambda x: f"Session lasted {math.expm1(x):.0f} seconds",
        "confirm_dwell_log": lambda x: f"{math.expm1(x):.0f} seconds on the confirmation screen",
        "cust_amount_z": lambda x: (
            f"{abs(x):.1f} standard deviations {'above' if x >= 0 else 'below'} the usual amount"
        ),
        "cust_amount_to_max": lambda x: f"{x:.1f} times the largest earlier payment",
        "cust_payments_30d": lambda x: f"{x:.0f} payments in the last 30 days",
        "cust_payments_24h": lambda x: f"{x:.0f} payments in the last 24 hours",
        "cust_outflow_24h_share": lambda x: f"{x:.0%} of the balance sent within 24 hours",
        "cust_new_payees_7d": lambda x: f"{x:.0f} new payees in the last 7 days",
        "cust_days_since_last": lambda x: f"{x:.1f} days since the previous payment",
        "cust_tenure_years": lambda x: f"Customer for {x:.1f} years",
        "cust_age_band": lambda x: f"Age band {AGE_BANDS[int(round(x))]}",
        "pair_recent_count": lambda x: (
            "No payments to this payee in the last month"
            if x < 0.05
            else f"About {x:.1f} payments to this payee in the last month"
        ),
        "pair_recent_sum_log": lambda x: f"About {_money(math.expm1(x))} sent to this payee in recent weeks",
        "pair_escalation": lambda x: f"{x:.1f} times the last payment to this payee",
        "pair_days_since_first": lambda x: (
            "First paid this payee less than a day ago"
            if x < 1
            else f"First paid this payee {x:.0f}{' or more' if x >= 60 else ''} days ago"
        ),
        "payee_confidence": lambda x: f"Payee confidence score {x * 1000:.0f} of 1000",
        "payee_fanin_7d": lambda x: f"{x:.0f} of our customers paid this account in 7 days",
        "payee_first_payer_share_7d": lambda x: (
            f"{x:.0%} of recent payments into this account were first-time payers"
        ),
        "payee_inflow_7d_log": lambda x: (
            f"{_money(math.expm1(x))} paid into this account by our customers in 7 days"
        ),
        "payee_first_seen_days": lambda x: (
            "Our customers first paid this account less than a day ago"
            if x < 1
            else f"Our customers first paid this account {x:.0f}{' or more' if x >= 60 else ''} days ago"
        ),
    }
    return formats[feature](v) if feature in formats else f"{FEATURE_LABELS.get(feature, feature)}: {v:.3g}"


def reason_codes(
    contrib: np.ndarray, row: np.ndarray, reference: str = "", top: int = 4, counter: int = 2
) -> list[dict]:
    """Largest contributions towards and against risk, with plain-language descriptions."""
    values = {f: float(row[i]) for i, f in enumerate(FEATURES)}
    totals: dict[str, float] = {}
    for i, f in enumerate(FEATURES):
        key = _GROUPED.get(f, f)
        totals[key] = totals.get(key, 0.0) + float(contrib[i])
    ordered = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
    increasing = [(k, c) for k, c in ordered if c > 0.05][:top]
    decreasing = [(k, c) for k, c in reversed(ordered) if c < -0.05][:counter]
    out = []
    for key, c in increasing + decreasing:
        missing = key in values and math.isnan(values[key])
        label = (
            MISSING_LABELS[key]
            if missing and key in MISSING_LABELS
            else GROUP_LABELS.get(key, FEATURE_LABELS.get(key, key))
        )
        out.append(
            {
                "feature": key,
                "label": label,
                "contribution": round(c, 4),
                "direction": "increases_risk" if c > 0 else "reduces_risk",
                "text": describe(key, values, reference),
            }
        )
    return out
