"""Load the simulated bank into PostgreSQL so the service and the web app have history to show.

Payments before the test window warm up the customer and payee state in memory. Payments in the test
window are scored with the deployed model bundle and the same feature, explanation and policy code
the API uses, then written as decisions. Only scam reports that would have arrived by the end of
the simulation are loaded as outcomes, so monitoring sees the same partial picture a bank would.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import insert

from ..features.build import events_from_frame, profiles_from_customers
from ..features.engine import FeatureEngine
from ..logs import get_logger
from ..models.explain import reason_codes
from ..models.registry import ModelBundle
from ..monitoring.jobs import refresh
from ..policy.costs import ACTIONS
from ..policy.decide import WARNINGS, decide
from ..sim.generator import EPOCH, FIRST_NAMES, LAST_NAMES, load
from ..sim.typologies import TYPOLOGY_NAMES
from .db import Base, Customer, CustomerStateRow, Database, Decision, Outcome, Payee, PayeeStateRow
from .scoring import json_safe

log = get_logger("interdict.seed")
NAMESPACE = uuid.UUID("6f1d3c52-9c1e-4a8e-9a0b-6b2d3a1f0c11")


def display_name(customer_id: str) -> str:
    h = int(hashlib.sha256(customer_id.encode()).hexdigest(), 16)
    return f"{FIRST_NAMES[h % len(FIRST_NAMES)]} {LAST_NAMES[(h // 97) % len(LAST_NAMES)]}"


def _chunks(rows: list[dict], size: int = 5000):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def _bulk(db: Database, model, rows: list[dict], chunk: int = 10_000) -> None:
    """Write rows in chunks, each in its own transaction. PostgreSQL gets COPY, which is far faster
    than INSERT over a slow link; SQLite (the tests) gets plain inserts."""
    if not rows:
        return
    table = model.__table__
    if not db.is_postgres:
        with db.session() as s:
            for part in _chunks(rows, chunk):
                s.execute(insert(model), part)
        return
    from psycopg.types.json import Jsonb

    columns = list(rows[0])
    statement = f"COPY {table.name} ({', '.join(columns)}) FROM STDIN"
    for n, part in enumerate(_chunks(rows, chunk), start=1):
        with db.engine.begin() as conn:
            raw = conn.connection.driver_connection
            with raw.cursor() as cur, cur.copy(statement) as copy:
                for row in part:
                    copy.write_row(
                        [Jsonb(v) if isinstance(v, (dict, list)) else v for v in (row[c] for c in columns)]
                    )
        log.info("seed_write", table=table.name, rows=min(n * chunk, len(rows)), of=len(rows))


def seed(db: Database, bundle: ModelBundle, data_dir: str, start_day: int | None = None) -> dict:
    started = time.time()
    sim = load(data_dir)
    payments, labels, customers, payees = sim.payments, sim.labels, sim.customers, sim.payees
    start_day = start_day if start_day is not None else bundle.metadata["windows"]["test_days"][0]
    now = (EPOCH + pd.Timedelta(days=sim.config.days)).to_pydatetime()
    day = ((payments["ts"] - EPOCH).dt.total_seconds() // 86_400).astype(int).to_numpy()

    Base.metadata.drop_all(db.engine)
    Base.metadata.create_all(db.engine)

    profiles = profiles_from_customers(customers)
    _bulk(
        db,
        Customer,
        [
            {
                "customer_id": cid,
                "display_name": display_name(cid),
                "age_band": prof[0],
                "vulnerable": prof[1],
                "tenure_start": prof[2],
            }
            for cid, prof in profiles.items()
        ],
    )
    _bulk(
        db,
        Payee,
        [
            {
                "payee_id": r.payee_id,
                "name": r.name,
                "confidence": None if pd.isna(r.confidence) else float(r.confidence),
            }
            for r in payees.itertuples()
        ],
        50_000,
    )
    log.info("seed_step", step="customers and payees written", seconds=round(time.time() - started, 1))

    engine = FeatureEngine(profiles)
    rows: list[list[float]] = []
    seed_mask = day >= start_day
    t0 = time.perf_counter()
    for event, in_window in zip(events_from_frame(payments), seed_mask, strict=True):
        features = engine.process(event)
        if in_window:
            rows.append(features)
    log.info("seed_step", step="ledger replayed", seconds=round(time.time() - started, 1))
    window = payments[seed_mask].reset_index(drop=True)
    window_labels = labels[seed_mask].reset_index(drop=True)
    X = np.asarray(rows, dtype=np.float64)
    raw = bundle.raw_score(X)
    p = bundle.calibrate(raw)
    pi = bundle.typology_probs(X)
    contrib = bundle.contributions(X)
    vulnerable = window["customer_id"].map(lambda c: profiles[c][1]).to_numpy(dtype=bool)
    amount = window["amount"].to_numpy()
    action_idx, costs, floor = decide(bundle.policy, p, pi, amount, vulnerable)
    per_payment_ms = (time.perf_counter() - t0) * 1000 / max(len(payments), 1)

    capacity = bundle.policy.config.holds_per_day
    holds_today: dict[str, int] = {}
    decision_rows = []
    scored_at = datetime.now(UTC)
    payment_dates = window["ts"].dt.strftime("%Y-%m-%d").to_numpy()
    for i, r in enumerate(window.itertuples()):
        action = ACTIONS[int(action_idx[i])]
        downgraded = False
        if action == "HOLD":
            if holds_today.get(payment_dates[i], 0) >= capacity:
                action, downgraded = "WARN", True
            else:
                holds_today[payment_dates[i]] = holds_today.get(payment_dates[i], 0) + 1
        likely = TYPOLOGY_NAMES[int(np.argmax(pi[i]))]
        cost = {a: round(float(c), 4) for a, c in zip(ACTIONS, costs[i], strict=True)}
        request = {
            "payment_id": r.payment_id,
            "created_at": r.ts.isoformat(),
            "customer_id": r.customer_id,
            "payee_id": r.payee_id,
            "amount": f"{r.amount:.2f}",
            "currency": "GBP",
            "balance_before": f"{r.balance_before:.2f}",
            "reference": r.reference or "",
            "cop_result": r.cop_result if isinstance(r.cop_result, str) else None,
            "payee_added_seconds_before": None
            if pd.isna(r.payee_added_seconds_before)
            else r.payee_added_seconds_before,
            "payee_confidence": None if pd.isna(r.payee_confidence) else r.payee_confidence,
            "session": {
                "channel": r.channel,
                "device_known": bool(r.device_known),
                "active_call": bool(r.active_call),
                "remote_access": bool(r.remote_access),
                "session_seconds": r.session_seconds,
                "confirm_dwell_seconds": r.confirm_dwell_seconds,
            },
            "source": "replay",
        }
        decision_rows.append(
            {
                "decision_id": uuid.uuid5(NAMESPACE, r.payment_id).hex,
                "payment_id": r.payment_id,
                "customer_id": r.customer_id,
                "payee_id": r.payee_id,
                "event_ts": r.ts.floor("us").to_pydatetime(),
                "scored_at": scored_at,
                "amount": round(float(r.amount), 2),
                "request": request,
                "features": json_safe(rows[i]),
                "raw_score": float(raw[i]),
                "probability": float(p[i]),
                "typology_probs": {t: round(float(v), 4) for t, v in zip(TYPOLOGY_NAMES, pi[i], strict=True)},
                "likely_typology": likely,
                "action": action,
                "expected_costs": cost,
                "priority": cost["ALLOW"] - cost[action],
                "reasons": reason_codes(contrib[i], X[i], r.reference),
                "warning_text": WARNINGS[likely] if action != "ALLOW" else None,
                "risk_floor_applied": bool(floor[i]),
                "capacity_downgraded": downgraded,
                "model_version": bundle.version,
                "latency_ms": round(per_payment_ms, 3),
                "status": "OPEN" if action == "HOLD" else "CLOSED",
                "review_outcome": None,
                "review_note": None,
                "reviewed_at": None,
            }
        )

    # Analysts have worked every hold except those from the final day.
    review_cutoff = now - timedelta(days=1)
    rng = np.random.default_rng(11)
    outcome_rows: dict[str, dict] = {}
    for row, lab in zip(decision_rows, window_labels.itertuples(), strict=True):
        if lab.is_scam and pd.notna(lab.reported_ts) and lab.reported_ts.floor("us").to_pydatetime() <= now:
            outcome_rows[row["payment_id"]] = {
                "payment_id": row["payment_id"],
                "is_scam": True,
                "typology": lab.typology,
                "reported_at": lab.reported_ts.floor("us").to_pydatetime(),
                "source": "customer_report",
            }
        if row["action"] == "HOLD" and row["event_ts"] < review_cutoff:
            reviewed = row["event_ts"] + timedelta(hours=float(rng.uniform(0.3, 5.0)))
            if lab.is_scam:
                row.update(
                    status="CONFIRMED_SCAM",
                    review_outcome="CONFIRM_SCAM",
                    reviewed_at=reviewed,
                    review_note="Customer confirmed on the call that they had been told to make the payment.",
                )
                outcome_rows.setdefault(
                    row["payment_id"],
                    {
                        "payment_id": row["payment_id"],
                        "is_scam": True,
                        "typology": lab.typology,
                        "reported_at": reviewed,
                        "source": "analyst",
                    },
                )
            else:
                row.update(
                    status="RELEASED",
                    review_outcome="RELEASE",
                    reviewed_at=reviewed,
                    review_note="Customer verified the payee independently. Payment released.",
                )

    log.info("seed_step", step="test window scored", seconds=round(time.time() - started, 1))
    _bulk(db, Decision, decision_rows)
    _bulk(db, Outcome, list(outcome_rows.values()))
    state_time = now
    _bulk(
        db,
        CustomerStateRow,
        [
            {"customer_id": cid, "state": st.to_dict(), "updated_at": state_time}
            for cid, st in engine.customers.items()
        ],
    )
    _bulk(
        db,
        PayeeStateRow,
        [
            {"payee_id": pid, "state": st.to_dict(), "updated_at": state_time}
            for pid, st in engine.payees.items()
        ],
        50_000,
    )
    log.info("seed_step", step="decisions and state written", seconds=round(time.time() - started, 1))
    with db.session() as s:
        refresh(s, bundle)

    summary = {
        "decisions": len(decision_rows),
        "holds": sum(r["action"] == "HOLD" for r in decision_rows),
        "warns": sum(r["action"] == "WARN" for r in decision_rows),
        "outcomes": len(outcome_rows),
        "customers": len(profiles),
        "payees": len(payees),
        "seconds": round(time.time() - started, 1),
    }
    log.info("seeded", **summary)
    return summary
