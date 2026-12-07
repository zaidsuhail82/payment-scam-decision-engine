"""Scoring: features, model, calibration, explanation and decision for one payment.

``Scorer.evaluate`` is pure: it reads state and returns a result without side effects. ``score``
wraps it in a database transaction that locks the customer's and the payee's state rows, so two
payments from the same customer cannot both read the same "previous" state.
"""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from ..features.engine import CustomerState, PayeeState, compute_features, update_state
from ..features.schema import FEATURES, PaymentEvent
from ..models.explain import reason_codes
from ..models.registry import ModelBundle
from ..policy.costs import ACTIONS
from ..policy.decide import WARNINGS, decide
from ..sim.typologies import TYPOLOGY_NAMES
from .db import Customer, CustomerStateRow, Decision, Payee, PayeeStateRow
from .schemas import PaymentRequest


class UnknownCustomerError(LookupError):
    pass


@dataclass
class Evaluation:
    features: list[float]
    raw_score: float
    probability: float
    typology_probs: np.ndarray
    action: str
    expected_costs: dict[str, float]
    risk_floor_applied: bool
    reasons: list[dict]

    @property
    def likely_typology(self) -> str:
        return TYPOLOGY_NAMES[int(np.argmax(self.typology_probs))]


class Scorer:
    def __init__(self, bundle: ModelBundle) -> None:
        self.bundle = bundle

    def evaluate(self, event: PaymentEvent, cs: CustomerState, ps: PayeeState) -> Evaluation:
        row = compute_features(event, cs, ps)
        X = np.asarray([row], dtype=np.float64)
        raw = float(self.bundle.raw_score(X)[0])
        p = float(self.bundle.calibrate(np.array([raw]))[0])
        pi = self.bundle.typology_probs(X)[0]
        actions, costs, floor = decide(
            self.bundle.policy,
            np.array([p]),
            pi.reshape(1, -1),
            np.array([event.amount]),
            np.array([cs.vulnerable]),
        )
        contrib = self.bundle.contributions(X)[0]
        return Evaluation(
            features=row,
            raw_score=raw,
            probability=p,
            typology_probs=pi,
            action=ACTIONS[int(actions[0])],
            expected_costs={a: round(float(c), 4) for a, c in zip(ACTIONS, costs[0], strict=True)},
            risk_floor_applied=bool(floor[0]),
            reasons=reason_codes(contrib, np.asarray(row), event.reference),
        )


def event_from_request(req: PaymentRequest, payee_confidence: float | None) -> PaymentEvent:
    return PaymentEvent(
        payment_id=req.payment_id,
        ts=req.created_at.timestamp(),
        customer_id=req.customer_id,
        payee_id=req.payee_id,
        amount=float(req.amount),
        balance_before=float(req.balance_before),
        channel=req.session.channel,
        device_known=req.session.device_known,
        active_call=req.session.active_call,
        remote_access=req.session.remote_access,
        session_seconds=req.session.session_seconds,
        confirm_dwell_seconds=req.session.confirm_dwell_seconds,
        payee_added_seconds_before=req.payee_added_seconds_before,
        cop_result=req.cop_result,
        reference=req.reference,
        payee_confidence=req.payee_confidence if req.payee_confidence is not None else payee_confidence,
    )


def json_safe(values: list[float]) -> list[float | None]:
    return [
        None if (v is None or (isinstance(v, float) and math.isnan(v))) else round(float(v), 6)
        for v in values
    ]


def _insert_ignore(session: Session, table, values: dict) -> None:
    dialect = session.get_bind().dialect.name
    stmt = (pg_insert if dialect == "postgresql" else sqlite_insert)(table).values(**values)
    session.execute(stmt.on_conflict_do_nothing())


def _lock_states(
    session: Session, customer_id: str, payee_id: str, now: datetime
) -> tuple[CustomerStateRow, PayeeStateRow, Customer]:
    customer = session.get(Customer, customer_id)
    if customer is None:
        raise UnknownCustomerError(customer_id)
    fresh = CustomerState(customer_id, customer.age_band, customer.vulnerable, customer.tenure_start)
    _insert_ignore(
        session,
        CustomerStateRow.__table__,
        {"customer_id": customer_id, "state": fresh.to_dict(), "updated_at": now},
    )
    _insert_ignore(
        session,
        PayeeStateRow.__table__,
        {"payee_id": payee_id, "state": PayeeState(payee_id).to_dict(), "updated_at": now},
    )
    # Always lock customer before payee so concurrent requests cannot deadlock.
    c_row = session.execute(
        select(CustomerStateRow).where(CustomerStateRow.customer_id == customer_id).with_for_update()
    ).scalar_one()
    p_row = session.execute(
        select(PayeeStateRow).where(PayeeStateRow.payee_id == payee_id).with_for_update()
    ).scalar_one()
    return c_row, p_row, customer


def holds_on_day(session: Session, ts: datetime) -> int:
    start = ts.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=1)
    stmt = (
        select(func.count())
        .select_from(Decision)
        .where(Decision.action == "HOLD", Decision.event_ts >= start, Decision.event_ts < end)
    )
    return int(session.execute(stmt).scalar_one())


def score(session: Session, scorer: Scorer, req: PaymentRequest) -> tuple[Decision, bool]:
    """Score and persist one payment. Returns (decision, replayed)."""
    started = time.perf_counter()
    existing = session.execute(
        select(Decision).where(Decision.payment_id == req.payment_id)
    ).scalar_one_or_none()
    if existing is not None:
        return existing, True

    now = datetime.now(UTC)
    c_row, p_row, customer = _lock_states(session, req.customer_id, req.payee_id, now)
    # Re-check under the lock: a concurrent request with the same payment_id may have committed.
    existing = session.execute(
        select(Decision).where(Decision.payment_id == req.payment_id)
    ).scalar_one_or_none()
    if existing is not None:
        return existing, True

    payee = session.get(Payee, req.payee_id)
    event = event_from_request(req, payee.confidence if payee else None)
    cs = CustomerState.from_dict(c_row.state)
    ps = PayeeState.from_dict(p_row.state)
    result = scorer.evaluate(event, cs, ps)

    action = result.action
    downgraded = False
    capacity = scorer.bundle.policy.config.holds_per_day
    if action == "HOLD" and holds_on_day(session, req.created_at) >= capacity:
        action, downgraded = "WARN", True

    update_state(event, cs, ps)
    c_row.state, c_row.updated_at = cs.to_dict(), now
    p_row.state, p_row.updated_at = ps.to_dict(), now

    decision = Decision(
        decision_id=uuid.uuid4().hex,
        payment_id=req.payment_id,
        customer_id=req.customer_id,
        payee_id=req.payee_id,
        event_ts=req.created_at,
        scored_at=now,
        amount=req.amount,
        request=req.model_dump(mode="json"),
        features=json_safe(result.features),
        raw_score=result.raw_score,
        probability=result.probability,
        typology_probs={
            t: round(float(v), 4) for t, v in zip(TYPOLOGY_NAMES, result.typology_probs, strict=True)
        },
        likely_typology=result.likely_typology,
        action=action,
        expected_costs=result.expected_costs,
        priority=result.expected_costs["ALLOW"] - result.expected_costs[action],
        reasons=result.reasons,
        warning_text=WARNINGS[result.likely_typology] if action != "ALLOW" else None,
        risk_floor_applied=result.risk_floor_applied,
        capacity_downgraded=downgraded,
        model_version=scorer.bundle.version,
        latency_ms=0.0,
        status="OPEN" if action == "HOLD" else "CLOSED",
    )
    decision.latency_ms = round((time.perf_counter() - started) * 1000, 2)
    session.add(decision)
    session.flush()
    return decision, False


def feature_dict(values: list[float | None]) -> dict[str, float | None]:
    return dict(zip(FEATURES, values, strict=True))
