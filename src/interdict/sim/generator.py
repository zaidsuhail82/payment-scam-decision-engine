"""Synthetic UK Faster Payments ledger with authorised push payment scam journeys.

The simulator produces what a sending bank sees when a customer submits an outbound payment
(amount, payee, session telemetry, Confirmation of Payee result, reference text, an external payee
confidence score) and, separately, the ground truth it only learns later (scam or not, typology,
report date). Genuine behaviour is deliberately noisy: customers add new payees, buy cars, move
savings, talk on the phone while banking and pay crypto exchanges. Scams therefore overlap with
genuine activity instead of being separable by a single rule.

The first ``burn_in_days`` give every customer a payment history before any model sees the data,
so features do not start from an empty ledger.

Two shifts are built in so monitoring has something real to find:
  * concept drift: from ``concept_drift_day`` a messaging-app impersonation campaign starts whose
    payments lack the signals the model learned for impersonation;
  * covariate shift: from ``telemetry_shift_day`` an app release changes session telemetry for
    every customer.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .typologies import (
    AGE_BANDS,
    COP_RESULTS,
    MESSAGING_IMPERSONATION,
    TYPOLOGIES,
    Typology,
)

EPOCH = pd.Timestamp("2026-06-01T00:00:00Z")
DAY = 86_400.0

AGE_PROBS = np.array([0.11, 0.18, 0.17, 0.17, 0.15, 0.12, 0.10])
VULNERABLE_BY_AGE = np.array([0.03, 0.02, 0.02, 0.03, 0.04, 0.08, 0.16])

# Relative likelihood of a genuine payment by hour of day (00:00 to 23:00).
LEGIT_HOURS = np.array(
    [
        0.3,
        0.15,
        0.1,
        0.08,
        0.08,
        0.15,
        0.4,
        0.8,
        1.2,
        1.4,
        1.5,
        1.6,
        1.8,
        1.7,
        1.5,
        1.5,
        1.6,
        1.9,
        2.1,
        2.2,
        2.0,
        1.6,
        1.1,
        0.6,
    ]
)
LEGIT_HOURS = LEGIT_HOURS / LEGIT_HOURS.sum()

FIRST_NAMES = (
    "Amelia",
    "Oliver",
    "Aisha",
    "Daniel",
    "Priya",
    "Thomas",
    "Fatima",
    "James",
    "Chloe",
    "Mohammed",
    "Grace",
    "Samuel",
    "Leah",
    "Kwame",
    "Hannah",
    "Ravi",
    "Zara",
    "Owen",
    "Sofia",
    "Ethan",
    "Maryam",
    "Lucas",
    "Ella",
    "Arjun",
    "Isla",
    "Bilal",
    "Megan",
    "Tariq",
    "Ruby",
    "Callum",
)
LAST_NAMES = (
    "Khan",
    "Smith",
    "Patel",
    "Jones",
    "Williams",
    "Taylor",
    "Brown",
    "Ahmed",
    "Davies",
    "Evans",
    "Wilson",
    "Thomas",
    "Hussain",
    "Roberts",
    "Walker",
    "Wright",
    "Robinson",
    "Ali",
    "Hughes",
    "Green",
    "Begum",
    "Clarke",
    "Hall",
    "Shah",
    "Lewis",
    "Morgan",
    "Okafor",
    "Wood",
    "Mensah",
    "Turner",
)
BILLERS = (
    "Northgate Energy",
    "Kestrel Water",
    "Harbour Council Tax",
    "Fieldline Broadband",
    "Arden Mobile",
    "Brookside Lettings",
    "Calder Property Group",
    "Meridian Gym",
    "Larchmont Insurance",
    "Thornbury Housing",
    "Ashby Telecom",
    "Wexford Energy",
    "Pennine Water",
    "Lowfield Council",
)
PLATFORMS = ("Halyard Invest ISA", "Cobalt Wealth", "Tidewater Stocks")
EXCHANGES = ("Quartz Digital Exchange", "Ledgerline Crypto")
ITEMS = (
    "sofa",
    "iphone",
    "ps5",
    "bike",
    "puppy",
    "concert tickets",
    "laptop",
    "camera",
    "trainers",
    "car parts",
    "wedding dress",
    "caravan",
    "watch",
    "tablet",
)
BIG_ITEMS = ("car", "van", "house deposit", "completion", "kitchen", "roof repair", "tuition")

REFERENCES = {
    "none": ("", "", "payment", "thanks", "transfer", "ref {n}", "{initials}"),
    "goods": ("{item}", "{item} deposit", "payment for {item}", "order {n}", "{item} balance"),
    "safe": ("safe account", "secure transfer", "account protection", "moving funds", "fraud team"),
    "investment": ("investment", "trading account", "portfolio top up", "isa top up", "bond {n}"),
    "crypto": ("btc", "crypto wallet", "usdt", "coin deposit", "wallet top up"),
    "fee": ("release fee", "admin fee", "customs fee", "loan fee", "tax clearance", "processing fee"),
    "personal": ("gift", "for you", "flight home", "hospital bill", "help with rent", "birthday", "love you"),
}


@dataclass(frozen=True)
class SimConfig:
    n_customers: int = 12_000
    days: int = 180
    burn_in_days: int = (
        60  # history only: builds customer and payee state, never used for training or evaluation
    )
    seed: int = 7
    scam_journeys_per_day: float = 4.6
    mule_pool: int = 4000
    mule_reuse: float = 0.25
    trader_pool: int = 500
    sleeper_mule_share: float = 0.4
    never_reported: float = 0.08
    concept_drift_day: int = 155
    drift_journeys_per_day: float = 3.0
    telemetry_shift_day: int = 165


@dataclass
class SimResult:
    payments: pd.DataFrame
    labels: pd.DataFrame
    customers: pd.DataFrame
    payees: pd.DataFrame
    config: SimConfig


class _Payees:
    """Registry of every payee account the simulation creates."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.rows: list[dict] = []
        self._ids: set[str] = set()

    def new(
        self, kind: str, name: str, confidence_mean: float, confidence_sd: float, p_missing: float
    ) -> str:
        while True:
            pid = "PY" + "".join(self.rng.choice(list("0123456789ABCDEF"), 10))
            if pid not in self._ids:
                break
        self._ids.add(pid)
        conf = None
        if self.rng.random() >= p_missing:
            conf = float(np.clip(self.rng.normal(confidence_mean, confidence_sd), 0, 1000))
        self.rows.append({"payee_id": pid, "kind": kind, "name": name, "confidence": conf})
        return pid

    def confidence(self) -> dict[str, float | None]:
        return {r["payee_id"]: r["confidence"] for r in self.rows}


def _person(rng: np.random.Generator) -> str:
    return f"{rng.choice(FIRST_NAMES)[0]}. {rng.choice(LAST_NAMES)}"


def _reference(rng: np.random.Generator, group: str) -> str:
    template = str(rng.choice(REFERENCES[group]))
    text = template.format(
        n=int(rng.integers(1000, 99999)),
        item=rng.choice(ITEMS),
        initials=f"{rng.choice(FIRST_NAMES)[0]}{rng.choice(LAST_NAMES)[0]}".lower(),
    )
    return text[:18].strip()  # Faster Payments references are limited to 18 characters


def _pick(rng: np.random.Generator, probs: dict[str, float]) -> str:
    keys = list(probs)
    p = np.array([probs[k] for k in keys])
    return str(rng.choice(keys, p=p / p.sum()))


def _hour(rng: np.random.Generator, window: tuple[int, int] | None) -> float:
    if window is not None and rng.random() < 0.8:
        return float(rng.uniform(window[0], window[1] + 1))
    return float(rng.choice(24, p=LEGIT_HOURS) + rng.random())


def _telemetry(
    rng: np.random.Generator, typ: Typology | None, new_payee: bool, shifted: bool, big: bool = False
) -> dict:
    if typ is None:
        call = rng.random() < (0.15 if big else 0.035 if new_payee else 0.02)
        remote = rng.random() < 0.003
        new_device = rng.random() < 0.05
        session = rng.lognormal(math.log(160 if new_payee else 85), 0.7)
        dwell = rng.lognormal(math.log(6.5 if new_payee else 3.5), 0.8)
    else:
        call = rng.random() < typ.p_call
        remote = rng.random() < typ.p_remote
        new_device = rng.random() < typ.p_new_device
        session = rng.lognormal(math.log(typ.session_median_s), 0.7)
        dwell = rng.lognormal(math.log(typ.dwell_median_s), 0.8)
    if shifted:
        session *= 1.6
        dwell *= 0.75
        new_device = new_device or rng.random() < 0.07
    return {
        "channel": "web" if rng.random() < 0.2 else "mobile",
        "device_known": not new_device,
        "active_call": bool(call),
        "remote_access": bool(remote),
        "session_seconds": round(float(session), 1),
        "confirm_dwell_seconds": round(float(dwell), 2),
    }


def simulate(config: SimConfig | None = None) -> SimResult:
    cfg = config or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    payees = _Payees(rng)
    n = cfg.n_customers

    # Customer profiles.
    age_idx = rng.choice(len(AGE_BANDS), size=n, p=AGE_PROBS)
    vulnerable = rng.random(n) < VULNERABLE_BY_AGE[age_idx]
    tenure_days = rng.integers(30, 4000, size=n)
    income = rng.lognormal(math.log(2300), 0.45, size=n)
    customer_ids = [f"C{100000 + i}" for i in range(n)]

    billers = [payees.new("biller", name, 900, 40, 0.1) for name in BILLERS]
    platforms = [payees.new("platform", name, 920, 30, 0.05) for name in PLATFORMS]
    exchanges = [payees.new("exchange", name, 700, 60, 0.05) for name in EXCHANGES]
    traders = [payees.new("trader", _person(rng), 720, 150, 0.3) for _ in range(cfg.trader_pool)]
    mules = []
    for _ in range(cfg.mule_pool):
        sleeper = rng.random() < cfg.sleeper_mule_share
        pid = payees.new(
            "mule_sleeper" if sleeper else "mule_fresh",
            _person(rng),
            650 if sleeper else 450,
            150 if sleeper else 170,
            0.35,
        )
        mules.append((pid, sleeper))

    # Scam journeys, generated globally and attached to victims.
    scam_events: dict[int, list[dict]] = defaultdict(list)
    typ_names = list(TYPOLOGIES)
    typ_share = np.array([TYPOLOGIES[t].share for t in typ_names])
    susceptibility = {
        t: (np.array(TYPOLOGIES[t].age_bias)[age_idx] * (1 + 1.5 * vulnerable)) for t in typ_names
    }
    susceptibility["messaging"] = np.array(MESSAGING_IMPERSONATION.age_bias)[age_idx] * (1 + 1.5 * vulnerable)
    used_mules: list[int] = []
    unused = list(range(cfg.mule_pool))
    rng.shuffle(unused)
    journey_no = 0

    def take_mule(prefer_sleeper: bool, allow_reuse: bool = True) -> str:
        if allow_reuse and used_mules and rng.random() < cfg.mule_reuse:
            pool = [i for i in used_mules if mules[i][1]] if prefer_sleeper else used_mules
            idx = int(rng.choice(pool or used_mules))
        else:
            if prefer_sleeper:
                candidates = [i for i in unused if mules[i][1]] or unused
                idx = candidates[0]
            else:
                idx = unused[0] if unused else int(rng.integers(cfg.mule_pool))
            if idx in unused:
                unused.remove(idx)
            used_mules.append(idx)
        return mules[idx][0]

    for day in range(cfg.days):
        starts = [
            ("typ", str(t))
            for t in rng.choice(typ_names, size=rng.poisson(cfg.scam_journeys_per_day), p=typ_share)
        ]
        if day >= cfg.concept_drift_day:
            starts += [("variant", "messaging")] * int(rng.poisson(cfg.drift_journeys_per_day))
        for source, key in starts:
            typ = MESSAGING_IMPERSONATION if source == "variant" else TYPOLOGIES[key]
            weights = susceptibility[key]
            victim = int(rng.choice(n, p=weights / weights.sum()))
            journey_no += 1
            journey_id = f"J{journey_no:05d}"
            k = int(rng.integers(typ.payments[0], typ.payments[1] + 1))
            t = day * DAY + _hour(rng, typ.hours) * 3600
            amount = float(rng.lognormal(math.log(typ.first_amount[0]), typ.first_amount[1]))
            mule = take_mule(prefer_sleeper=source == "variant", allow_reuse=source != "variant")
            seen_mules: set[str] = set()
            for j in range(k):
                if j > 0:
                    t += rng.uniform(*typ.gap_days) * DAY
                    amount *= rng.uniform(*typ.escalation)
                    if typ.name == "investment" and j == 3 and rng.random() < 0.3:
                        mule = take_mule(prefer_sleeper=False)
                if t >= cfg.days * DAY:
                    break
                new_payee = mule not in seen_mules
                seen_mules.add(mule)
                event = {
                    "t": t,
                    "payee_id": mule,
                    "amount": round(amount, 2),
                    "drain": rng.random() < typ.drain,
                    "kind": "scam",
                    "reference": _reference(rng, _pick(rng, typ.keywords)),
                    "cop_result": str(rng.choice(COP_RESULTS, p=np.array(typ.cop))) if new_payee else None,
                    "payee_added_seconds_before": float(rng.lognormal(math.log(160), 1.3))
                    if new_payee
                    else None,
                    "typ": typ,
                    "typology": typ.name,
                    "variant": key if source == "variant" else "standard",
                    "journey_id": journey_id,
                    "new_payee": new_payee,
                }
                scam_events[victim].append(event)
            if scam_events[victim] and scam_events[victim][-1]["journey_id"] == journey_id:
                last_t = max(e["t"] for e in scam_events[victim] if e["journey_id"] == journey_id)
                if rng.random() < cfg.never_reported:
                    reported = None
                else:
                    reported = (
                        last_t + rng.lognormal(math.log(typ.report_delay[0]), typ.report_delay[1]) * DAY
                    )
                for e in scam_events[victim]:
                    if e["journey_id"] == journey_id:
                        e["reported_t"] = reported

    payment_rows: list[dict] = []
    label_rows: list[dict] = []
    payment_no = 0

    for c in range(n):
        crng = np.random.default_rng([cfg.seed, c])
        cid = customer_ids[c]
        inc = float(income[c])
        balance = inc * crng.uniform(0.4, 3.0)
        payday = int(crng.integers(1, 29))
        daily_spend = inc * crng.uniform(0.45, 0.7) / 30.0
        events: list[dict] = []

        def schedule(
            payee_id: str,
            day_of_month: int,
            amount: float,
            ref: str,
            kind: str,
            events: list[dict] = events,
            crng: np.random.Generator = crng,
        ) -> None:
            for month_start in range(0, cfg.days, 30):
                d = month_start + day_of_month - 1
                if d < cfg.days:
                    jitter = amount * crng.normal(0, 0.03) if kind != "rent" else 0.0
                    events.append(
                        {
                            "t": d * DAY + _hour(crng, None) * 3600,
                            "payee_id": payee_id,
                            "amount": round(max(amount + jitter, 1.0), 2),
                            "kind": kind,
                            "reference": ref,
                        }
                    )

        if crng.random() < 0.7:
            landlord = (
                str(crng.choice(billers[5:7] + billers[9:10]))
                if crng.random() < 0.3
                else payees.new("person", _person(crng), 760, 120, 0.35)
            )
            schedule(landlord, int(crng.integers(1, 6)), inc * crng.uniform(0.25, 0.4), "rent", "rent")
        for b in crng.choice(len(BILLERS), size=int(crng.integers(1, 4)), replace=False):
            schedule(
                billers[int(b)],
                int(crng.integers(1, 29)),
                float(crng.lognormal(math.log(55), 0.4)),
                f"acct {int(crng.integers(10000, 99999))}",
                "bill",
            )
        savings = None
        if crng.random() < 0.5:
            savings = payees.new("own_account", "Own account", 820, 90, 0.3)
            schedule(savings, min(payday + 1, 28), inc * crng.uniform(0.05, 0.25), "savings", "savings")
        if crng.random() < 0.15:
            schedule(
                str(crng.choice(platforms)),
                min(payday + 2, 28),
                inc * crng.uniform(0.05, 0.2),
                str(crng.choice(("isa top up", "investment", "portfolio top up"))),
                "platform",
            )
        circle = [
            payees.new("person", _person(crng), 760, 120, 0.35) for _ in range(int(crng.integers(2, 7)))
        ]
        rate = float(crng.lognormal(math.log(0.18), 0.5))
        for _ in range(crng.poisson(rate * cfg.days)):
            group = _pick(crng, {"none": 0.6, "personal": 0.32, "goods": 0.06, "fee": 0.02})
            events.append(
                {
                    "t": crng.uniform(0, cfg.days) // 1 * DAY + _hour(crng, None) * 3600,
                    "payee_id": str(crng.choice(circle)),
                    "amount": round(float(crng.lognormal(math.log(40), 0.9)), 2),
                    "kind": "p2p",
                    "reference": _reference(crng, group),
                }
            )
        if savings and crng.random() < 0.6:
            for _ in range(crng.poisson(0.01 * cfg.days)):
                events.append(
                    {
                        "t": crng.integers(0, cfg.days) * DAY + _hour(crng, None) * 3600,
                        "payee_id": savings,
                        "amount": None,
                        "fraction": crng.uniform(0.3, 0.8),
                        "kind": "savings_lump",
                        "reference": "savings",
                    }
                )
        # Genuine first payments to new payees, some followed by repeat payments.
        for _ in range(crng.poisson(0.035 * cfg.days)):
            t0 = crng.uniform(0, cfg.days) // 1 * DAY + _hour(crng, None) * 3600
            if crng.random() < 0.35:
                pid = str(crng.choice(traders))
            else:
                pid = payees.new("person", _person(crng), 700, 160, 0.35)
            group = _pick(crng, {"goods": 0.45, "none": 0.4, "personal": 0.1, "fee": 0.05})
            events.append(
                {
                    "t": t0,
                    "payee_id": pid,
                    "amount": round(float(crng.lognormal(math.log(150), 1.1)), 2),
                    "kind": "new_payee",
                    "reference": _reference(crng, group),
                    "new_payee": True,
                }
            )
            staged = crng.random()
            if staged < 0.06:
                amt = float(crng.lognormal(math.log(300), 0.8))
                for stage in range(int(crng.integers(2, 5))):
                    t0 += crng.uniform(3, 15) * DAY
                    amt *= crng.uniform(1.2, 2.0)
                    if t0 < cfg.days * DAY:
                        events.append(
                            {
                                "t": t0,
                                "payee_id": pid,
                                "amount": round(amt, 2),
                                "kind": "staged",
                                "reference": f"stage {stage + 2}" if crng.random() < 0.5 else "materials",
                            }
                        )
            elif staged < 0.21:
                for _ in range(int(crng.integers(1, 4))):
                    t0 += crng.uniform(2, 20) * DAY
                    if t0 < cfg.days * DAY:
                        events.append(
                            {
                                "t": t0,
                                "payee_id": pid,
                                "amount": round(float(crng.lognormal(math.log(150), 0.8)), 2),
                                "kind": "repeat",
                                "reference": _reference(crng, group),
                            }
                        )
        for _ in range(crng.poisson(0.003 * cfg.days)):
            pid = payees.new("person", _person(crng), 780, 110, 0.35)
            item = str(crng.choice(BIG_ITEMS))
            events.append(
                {
                    "t": crng.uniform(0, cfg.days) // 1 * DAY + _hour(crng, (10, 18)) * 3600,
                    "payee_id": pid,
                    "amount": round(float(crng.uniform(2000, 15000)), 2),
                    "kind": "big_purchase",
                    "reference": (f"{item} deposit" if crng.random() < 0.5 else item)[:18],
                    "new_payee": True,
                    "big": True,
                }
            )
        if crng.random() < 0.03:
            exch = str(crng.choice(exchanges))
            for _ in range(int(crng.integers(1, 5))):
                events.append(
                    {
                        "t": crng.uniform(0, cfg.days) // 1 * DAY + _hour(crng, None) * 3600,
                        "payee_id": exch,
                        "amount": round(float(crng.lognormal(math.log(250), 0.9)), 2),
                        "kind": "crypto",
                        "reference": _reference(crng, "crypto"),
                    }
                )

        events.extend(scam_events.get(c, []))
        events.sort(key=lambda e: e["t"])

        seen: set[str] = set()
        last_t = 0.0
        next_payday = (payday - 1) * DAY
        for e in events:
            t = float(e["t"])
            while next_payday <= t:
                balance += inc
                next_payday += 30 * DAY
            balance = max(balance - daily_spend * (t - last_t) / DAY, min(balance, 50.0))
            last_t = t
            amount = e["amount"]
            if e.get("drain"):
                amount = balance * crng.uniform(0.55, 0.95)
            elif e["kind"] == "savings_lump":
                amount = balance * e["fraction"]
            if amount is None or amount > balance - 5:
                amount = balance * 0.98 if e["kind"] in ("scam", "savings_lump") else None
            if amount is None or amount < 5:
                continue
            amount = round(float(amount), 2)
            pid = e["payee_id"]
            is_new = pid not in seen
            seen.add(pid)
            typ = e.get("typ")
            shifted = t >= cfg.telemetry_shift_day * DAY
            tele = _telemetry(crng, typ, is_new, shifted, big=bool(e.get("big")))
            if typ is not None:
                cop = e["cop_result"] if is_new else None
                added = e["payee_added_seconds_before"] if is_new else None
                if is_new and cop is None:
                    cop = str(crng.choice(COP_RESULTS, p=np.array(typ.cop)))
                    added = float(crng.lognormal(math.log(160), 1.3))
            elif is_new:
                cop = str(crng.choice(COP_RESULTS, p=[0.82, 0.07, 0.04, 0.07]))
                added = float(crng.lognormal(math.log(100), 1.4))
            else:
                cop, added = None, None
            payment_no += 1
            pay_id = f"P{payment_no:08d}"
            payment_rows.append(
                {
                    "payment_id": pay_id,
                    "ts": t,
                    "customer_id": cid,
                    "payee_id": pid,
                    "amount": amount,
                    "currency": "GBP",
                    **tele,
                    "payee_added_seconds_before": None if added is None else round(added, 1),
                    "cop_result": cop,
                    "reference": e["reference"],
                    "balance_before": round(float(balance), 2),
                }
            )
            label_rows.append(
                {
                    "payment_id": pay_id,
                    "is_scam": typ is not None,
                    "typology": e.get("typology"),
                    "variant": e.get("variant"),
                    "journey_id": e.get("journey_id"),
                    "reported_ts": e.get("reported_t"),
                    "genuine_kind": None if typ is not None else e["kind"],
                }
            )
            balance -= amount

    payments = pd.DataFrame(payment_rows)
    labels = pd.DataFrame(label_rows)
    order = np.argsort(payments["ts"].to_numpy(), kind="stable")
    payments = payments.iloc[order].reset_index(drop=True)
    labels = labels.iloc[order].reset_index(drop=True)
    payments["ts"] = EPOCH + pd.to_timedelta(payments["ts"], unit="s")
    labels["reported_ts"] = EPOCH + pd.to_timedelta(labels["reported_ts"].astype(float), unit="s")
    confidence = payees.confidence()
    payments["payee_confidence"] = payments["payee_id"].map(confidence).astype(float)

    customers = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "age_band": [AGE_BANDS[i] for i in age_idx],
            "vulnerable": vulnerable,
            "tenure_start": EPOCH - pd.to_timedelta(tenure_days, unit="D"),
        }
    )
    payee_df = pd.DataFrame(payees.rows)
    return SimResult(payments=payments, labels=labels, customers=customers, payees=payee_df, config=cfg)


def save(result: SimResult, directory: str) -> None:
    import json
    import pathlib

    path = pathlib.Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    result.payments.to_parquet(path / "payments.parquet", index=False)
    result.labels.to_parquet(path / "labels.parquet", index=False)
    result.customers.to_parquet(path / "customers.parquet", index=False)
    result.payees.to_parquet(path / "payees.parquet", index=False)
    (path / "simulation.json").write_text(json.dumps(asdict(result.config), indent=2))


def load(directory: str) -> SimResult:
    import json
    import pathlib

    path = pathlib.Path(directory)
    cfg = SimConfig(**json.loads((path / "simulation.json").read_text()))
    return SimResult(
        payments=pd.read_parquet(path / "payments.parquet"),
        labels=pd.read_parquet(path / "labels.parquet"),
        customers=pd.read_parquet(path / "customers.parquet"),
        payees=pd.read_parquet(path / "payees.parquet"),
        config=cfg,
    )


def fingerprint(result: SimResult) -> str:
    """Content hash of the ledger. It does not depend on the file format or on how pandas stores
    timestamps and strings, so two runs of the simulator can be compared across machines."""
    digest = hashlib.sha256()
    for name in ("payments", "labels", "customers", "payees"):
        frame = getattr(result, name)
        for column in sorted(frame.columns):
            values = frame[column]
            if pd.api.types.is_datetime64_any_dtype(values):
                utc = pd.to_datetime(values, utc=True)
                data = (utc - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy().tobytes()
            elif pd.api.types.is_bool_dtype(values) or pd.api.types.is_numeric_dtype(values):
                data = values.to_numpy(dtype="float64", na_value=np.nan).tobytes()
            else:
                data = "\x1f".join("" if pd.isna(v) else str(v) for v in values).encode()
            digest.update(f"{name}.{column}:".encode())
            digest.update(data)
    return digest.hexdigest()[:16]
