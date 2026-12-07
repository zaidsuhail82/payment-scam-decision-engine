"""Point-in-time feature computation.

The same ``FeatureEngine`` code path builds the training set (by replaying the ledger in time order)
and serves live requests (with state loaded from PostgreSQL). Features for a payment are computed
from state that only contains earlier payments, and the state is updated afterwards, so there is
no look-ahead in training and no training/serving skew.

State is kept per customer and per receiving account. Windows are bucketed by calendar day and the
per-day set of distinct payers is capped, so the stored state stays bounded for high-volume billers.

Features that would otherwise grow with calendar time (how long ago a payee was first paid, how many
payments a relationship has, the money sent to a payee) are capped or exponentially decayed with a
30-day time constant. Without
that, their distribution drifts month by month for reasons unrelated to fraud.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any

from .schema import FEATURES, PaymentEvent

DAY = 86_400.0
WINDOW_DAYS = 7  # payee windows
HISTORY_DAYS = 30  # customer recent-payment window
AGE_CAP_DAYS = 60.0  # "days since" features stop counting here so they do not drift with calendar time
DECAY_DAYS = 30.0  # time constant of the decayed amount sent to a payee
FANIN_CAP = 256
COP_CODES = {"MATCH": 1, "CLOSE_MATCH": 2, "NO_MATCH": 3, "UNAVAILABLE": 4}

KEYWORDS: dict[str, tuple[str, ...]] = {
    "ref_safe": ("safe account", "secure", "protection", "moving funds", "fraud team"),
    "ref_investment": ("invest", "trading", "portfolio", "isa", "bond"),
    "ref_crypto": ("btc", "crypto", "usdt", "coin", "wallet"),
    "ref_fee": ("fee", "clearance", "processing", "release"),
    "ref_goods": (
        "deposit",
        "order",
        "payment for",
        "balance",
        "sofa",
        "iphone",
        "ps5",
        "bike",
        "puppy",
        "tickets",
        "laptop",
        "camera",
        "trainers",
        "car",
        "dress",
        "caravan",
        "watch",
        "tablet",
        "van",
        "kitchen",
        "roof",
        "completion",
        "stage",
        "materials",
    ),
    "ref_personal": ("gift", "for you", "flight", "hospital", "help", "birthday", "love"),
}


def reference_flags(reference: str) -> dict[str, float]:
    text = (reference or "").strip().lower()
    flags = {name: float(any(k in text for k in words)) for name, words in KEYWORDS.items()}
    flags["ref_empty"] = float(text == "")
    return flags


class CustomerState:
    __slots__ = (
        "customer_id",
        "age_band",
        "vulnerable",
        "tenure_start",
        "n",
        "mean_log",
        "m2",
        "max_amount",
        "last_ts",
        "recent",
        "payees",
    )

    def __init__(self, customer_id: str, age_band: int, vulnerable: bool, tenure_start: float) -> None:
        self.customer_id = customer_id
        self.age_band = age_band
        self.vulnerable = vulnerable
        self.tenure_start = tenure_start
        self.n = 0
        self.mean_log = 0.0
        self.m2 = 0.0
        self.max_amount = 0.0
        self.last_ts: float | None = None
        self.recent: list[list[float]] = []  # [ts, amount, is_new] within HISTORY_DAYS
        # payee -> [first_ts, decayed payment count, decayed amount sent, last_amount, last_ts, cop]
        self.payees: dict[str, list[float]] = {}

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__slots__}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CustomerState:
        obj = cls(data["customer_id"], data["age_band"], data["vulnerable"], data["tenure_start"])
        for key in cls.__slots__[4:]:
            setattr(obj, key, data[key])
        return obj


class PayeeState:
    __slots__ = ("payee_id", "first_seen", "days")

    def __init__(self, payee_id: str) -> None:
        self.payee_id = payee_id
        self.first_seen: float | None = None
        # day index -> [distinct payer ids (capped), inflow amount, inbound count, first-time payer count]
        self.days: dict[str, list[Any]] = {}

    def to_dict(self) -> dict[str, Any]:
        return {"payee_id": self.payee_id, "first_seen": self.first_seen, "days": self.days}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PayeeState:
        obj = cls(data["payee_id"])
        obj.first_seen = data["first_seen"]
        obj.days = data["days"]
        return obj


def _nan() -> float:
    return float("nan")


def compute_features(p: PaymentEvent, cs: CustomerState, ps: PayeeState) -> list[float]:
    """Features for ``p`` from state that holds only earlier payments. Does not mutate state."""
    f: dict[str, float] = {}
    amount = float(p.amount)
    balance = max(float(p.balance_before), 1.0)
    dt = datetime.fromtimestamp(p.ts, tz=UTC)
    hour = dt.hour + dt.minute / 60.0
    pair = cs.payees.get(p.payee_id)
    is_new = pair is None

    f["amount_log"] = math.log1p(amount)
    f["amount_to_balance"] = min(amount / balance, 5.0)
    f["is_new_payee"] = float(is_new)
    added = p.payee_added_seconds_before
    f["payee_added_minutes_log"] = math.log1p(added / 60.0) if (is_new and added is not None) else _nan()
    f["hour_sin"] = math.sin(2 * math.pi * hour / 24)
    f["hour_cos"] = math.cos(2 * math.pi * hour / 24)
    f["is_weekend"] = float(dt.weekday() >= 5)

    f["channel_web"] = float(p.channel == "web")
    f["device_known"] = float(bool(p.device_known))
    f["active_call"] = float(bool(p.active_call))
    f["remote_access"] = float(bool(p.remote_access))
    f["session_seconds_log"] = math.log1p(max(p.session_seconds, 0.0))
    f["confirm_dwell_log"] = math.log1p(max(p.confirm_dwell_seconds, 0.0))

    cop = COP_CODES.get(p.cop_result or "", 0) if is_new else int(pair[5])
    f["cop_match"] = float(cop == 1)
    f["cop_close_match"] = float(cop == 2)
    f["cop_no_match"] = float(cop == 3)
    f["cop_unavailable"] = float(cop == 4)

    f.update(reference_flags(p.reference))

    if cs.n >= 2:
        std = math.sqrt(cs.m2 / (cs.n - 1))
        f["cust_amount_z"] = max(min((math.log(amount) - cs.mean_log) / max(std, 0.25), 10.0), -10.0)
    else:
        f["cust_amount_z"] = _nan()
    f["cust_amount_to_max"] = min(amount / cs.max_amount, 50.0) if cs.max_amount > 0 else _nan()
    day_ago = p.ts - DAY
    week_ago = p.ts - WINDOW_DAYS * DAY
    month_ago = p.ts - HISTORY_DAYS * DAY
    sent_24h = 0.0
    n_24h = 0
    n_30d = 0
    new_7d = 0
    for ts, amt, was_new in cs.recent:
        if ts >= month_ago:
            n_30d += 1
        if ts >= week_ago and was_new:
            new_7d += 1
        if ts >= day_ago:
            n_24h += 1
            sent_24h += amt
    f["cust_payments_30d"] = float(n_30d)
    f["cust_payments_24h"] = float(n_24h)
    f["cust_outflow_24h_share"] = min((sent_24h + amount) / (balance + sent_24h), 5.0)
    f["cust_new_payees_7d"] = float(new_7d)
    f["cust_days_since_last"] = min((p.ts - cs.last_ts) / DAY, 60.0) if cs.last_ts is not None else _nan()
    f["cust_tenure_years"] = max(p.ts - cs.tenure_start, 0.0) / (365.25 * DAY)
    f["cust_age_band"] = float(cs.age_band)
    f["cust_vulnerable"] = float(cs.vulnerable)

    if is_new:
        f["pair_recent_count"] = 0.0
        f["pair_recent_sum_log"] = 0.0
        f["pair_escalation"] = _nan()
        f["pair_days_since_first"] = _nan()
    else:
        f["pair_recent_count"] = pair[1] * math.exp(-(p.ts - pair[4]) / (DECAY_DAYS * DAY))
        f["pair_recent_sum_log"] = math.log1p(pair[2] * math.exp(-(p.ts - pair[4]) / (DECAY_DAYS * DAY)))
        f["pair_escalation"] = min(amount / max(pair[3], 1.0), 50.0)
        f["pair_days_since_first"] = min((p.ts - pair[0]) / DAY, AGE_CAP_DAYS)

    conf = p.payee_confidence
    f["payee_confidence"] = conf / 1000.0 if conf is not None and not math.isnan(conf) else _nan()
    today = int(p.ts // DAY)
    payers: set[str] = set()
    inflow = 0.0
    inbound = 0
    first_time = 0
    for key, (ids, amt, count, first) in ps.days.items():
        if today - int(key) < WINDOW_DAYS:
            payers.update(ids)
            inflow += amt
            inbound += count
            first_time += first
    f["payee_fanin_7d"] = float(len(payers))
    f["payee_first_payer_share_7d"] = first_time / inbound if inbound else _nan()
    f["payee_inflow_7d_log"] = math.log1p(inflow)
    f["payee_first_seen_days"] = (
        min((p.ts - ps.first_seen) / DAY, AGE_CAP_DAYS) if ps.first_seen is not None else _nan()
    )

    return [f[name] for name in FEATURES]


def update_state(p: PaymentEvent, cs: CustomerState, ps: PayeeState) -> None:
    """Fold ``p`` into the customer and payee state after it has been scored."""
    amount = float(p.amount)
    pair = cs.payees.get(p.payee_id)
    is_new = pair is None

    cs.n += 1
    x = math.log(max(amount, 0.01))
    delta = x - cs.mean_log
    cs.mean_log += delta / cs.n
    cs.m2 += delta * (x - cs.mean_log)
    cs.max_amount = max(cs.max_amount, amount)
    cs.last_ts = p.ts
    cutoff = p.ts - HISTORY_DAYS * DAY
    cs.recent = [r for r in cs.recent if r[0] >= cutoff]
    cs.recent.append([p.ts, amount, float(is_new)])
    if is_new:
        cs.payees[p.payee_id] = [p.ts, 1, amount, amount, p.ts, COP_CODES.get(p.cop_result or "", 0)]
    else:
        pair[1] = pair[1] * math.exp(-(p.ts - pair[4]) / (DECAY_DAYS * DAY)) + 1.0
        pair[2] = pair[2] * math.exp(-(p.ts - pair[4]) / (DECAY_DAYS * DAY)) + amount
        pair[3] = amount
        pair[4] = p.ts

    today = int(p.ts // DAY)
    if ps.first_seen is None:
        ps.first_seen = p.ts
    key = str(today)
    bucket = ps.days.get(key)
    if bucket is None:
        bucket = [[], 0.0, 0, 0]
        ps.days[key] = bucket
    if p.customer_id not in bucket[0] and len(bucket[0]) < FANIN_CAP:
        bucket[0].append(p.customer_id)
    bucket[1] += amount
    bucket[2] += 1
    bucket[3] += int(is_new)
    for old in [k for k in ps.days if today - int(k) >= WINDOW_DAYS]:
        del ps.days[old]


class FeatureEngine:
    """In-memory state store used for offline replay and for warming the online store."""

    def __init__(self, profiles: dict[str, tuple[int, bool, float]]) -> None:
        self.profiles = profiles
        self.customers: dict[str, CustomerState] = {}
        self.payees: dict[str, PayeeState] = {}

    def customer(self, customer_id: str) -> CustomerState:
        state = self.customers.get(customer_id)
        if state is None:
            age_band, vulnerable, tenure_start = self.profiles[customer_id]
            state = CustomerState(customer_id, age_band, vulnerable, tenure_start)
            self.customers[customer_id] = state
        return state

    def payee(self, payee_id: str) -> PayeeState:
        state = self.payees.get(payee_id)
        if state is None:
            state = PayeeState(payee_id)
            self.payees[payee_id] = state
        return state

    def process(self, p: PaymentEvent) -> list[float]:
        cs = self.customer(p.customer_id)
        ps = self.payee(p.payee_id)
        row = compute_features(p, cs, ps)
        update_state(p, cs, ps)
        return row
