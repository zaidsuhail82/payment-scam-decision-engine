"""HTTP routes."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from sqlalchemy import desc, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..logs import get_logger
from ..models.registry import ModelBundle
from ..monitoring.jobs import refresh
from ..policy.costs import PolicyConfig
from ..policy.optimise import compare_policies, fit_policy
from ..sim.typologies import TYPOLOGY_NAMES
from .db import Customer, Database, Decision, MonitoringSnapshot, Payee
from .schemas import (
    DecisionDetail,
    DecisionPage,
    DecisionResponse,
    PaymentRequest,
    PolicyWhatIf,
    ReviewRequest,
)
from .scoring import Scorer, UnknownCustomerError, feature_dict, score

log = get_logger("interdict.api")
router = APIRouter(prefix="/api/v1")
ops = APIRouter()

DECISIONS = Counter("interdict_decisions_total", "Payments scored, by action", ["action"])
LATENCY = Histogram(
    "interdict_scoring_seconds",
    "Time to score and persist one payment",
    buckets=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0),
)


def get_db(request: Request) -> Database:
    return request.app.state.db


def get_session(request: Request):
    with request.app.state.db.session() as session:
        yield session


def get_scorer(request: Request) -> Scorer:
    return request.app.state.scorer


SessionDep = Annotated[Session, Depends(get_session)]
ScorerDep = Annotated[Scorer, Depends(get_scorer)]


def as_utc(value: datetime | None) -> datetime | None:
    """SQLite drops timezone information; every timestamp the API returns is explicitly UTC."""
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def to_response(d: Decision, payee_name: str | None = None, replayed: bool = False) -> DecisionResponse:
    return DecisionResponse(
        decision_id=d.decision_id,
        payment_id=d.payment_id,
        customer_id=d.customer_id,
        payee_id=d.payee_id,
        payee_name=payee_name,
        created_at=as_utc(d.event_ts),
        scored_at=as_utc(d.scored_at),
        amount=float(d.amount),
        action=d.action,
        probability=d.probability,
        likely_typology=d.likely_typology,
        typology_probs=d.typology_probs,
        expected_costs=d.expected_costs,
        reasons=d.reasons,
        warning_text=d.warning_text,
        risk_floor_applied=d.risk_floor_applied,
        capacity_downgraded=d.capacity_downgraded,
        model_version=d.model_version,
        latency_ms=d.latency_ms,
        status=d.status,
        review_outcome=d.review_outcome,
        review_note=d.review_note,
        reviewed_at=as_utc(d.reviewed_at),
        replayed=replayed,
    )


def _payee_names(session: Session, ids: set[str]) -> dict[str, str]:
    if not ids:
        return {}
    return dict(session.execute(select(Payee.payee_id, Payee.name).where(Payee.payee_id.in_(ids))).all())


# Scoring and decisions ------------------------------------------------------------------------------


@router.post(
    "/payments/score",
    response_model=DecisionResponse,
    tags=["decisions"],
    summary="Score an outbound payment and decide whether to allow, warn or hold it",
)
def score_payment(
    req: PaymentRequest, session: SessionDep, scorer: ScorerDep, response: Response
) -> DecisionResponse:
    with LATENCY.time():
        try:
            decision, replayed = score(session, scorer, req)
        except UnknownCustomerError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown customer {exc.args[0]}") from exc
        except IntegrityError:
            # Another request with the same payment_id committed first: return its decision.
            session.rollback()
            decision = session.execute(
                select(Decision).where(Decision.payment_id == req.payment_id)
            ).scalar_one()
            replayed = True
    if replayed:
        response.headers["Idempotent-Replayed"] = "true"
    else:
        DECISIONS.labels(decision.action).inc()
        log.info(
            "payment_scored",
            payment_id=decision.payment_id,
            action=decision.action,
            probability=round(decision.probability, 5),
            latency_ms=decision.latency_ms,
            model_version=decision.model_version,
        )
    return to_response(decision, _payee_names(session, {decision.payee_id}).get(decision.payee_id), replayed)


@router.get("/decisions", response_model=DecisionPage, tags=["decisions"])
def list_decisions(
    session: SessionDep,
    action: Literal["ALLOW", "WARN", "HOLD"] | None = None,
    status: Literal["OPEN", "CLOSED", "RELEASED", "CONFIRMED_SCAM"] | None = None,
    day: date | None = None,
    customer_id: str | None = None,
    sort: Literal["priority", "time", "probability"] = "time",
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> DecisionPage:
    stmt = select(Decision)
    if action:
        stmt = stmt.where(Decision.action == action)
    if status:
        stmt = stmt.where(Decision.status == status)
    if customer_id:
        stmt = stmt.where(Decision.customer_id == customer_id)
    if day:
        start = datetime.combine(day, time.min, tzinfo=UTC)
        stmt = stmt.where(Decision.event_ts >= start, Decision.event_ts < start + timedelta(days=1))
    total = session.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
    order = {
        "priority": desc(Decision.priority),
        "time": desc(Decision.event_ts),
        "probability": desc(Decision.probability),
    }[sort]
    rows = session.execute(stmt.order_by(order).limit(limit).offset(offset)).scalars().all()
    names = _payee_names(session, {r.payee_id for r in rows})
    return DecisionPage(
        items=[to_response(r, names.get(r.payee_id)) for r in rows], total=total, limit=limit, offset=offset
    )


@router.get("/decisions/{decision_id}", response_model=DecisionDetail, tags=["decisions"])
def get_decision(decision_id: str, session: SessionDep) -> DecisionDetail:
    d = session.get(Decision, decision_id)
    if d is None:
        raise HTTPException(status_code=404, detail="Decision not found")
    base = to_response(d, _payee_names(session, {d.payee_id}).get(d.payee_id))
    return DecisionDetail(**base.model_dump(), request=d.request, features=feature_dict(d.features))


@router.post("/decisions/{decision_id}/review", response_model=DecisionResponse, tags=["decisions"])
def review_decision(decision_id: str, body: ReviewRequest, session: SessionDep) -> DecisionResponse:
    d = session.execute(
        select(Decision).where(Decision.decision_id == decision_id).with_for_update()
    ).scalar_one_or_none()
    if d is None:
        raise HTTPException(status_code=404, detail="Decision not found")
    if d.action != "HOLD":
        raise HTTPException(status_code=409, detail="Only held payments can be reviewed")
    if d.status != "OPEN":
        raise HTTPException(status_code=409, detail=f"Payment already reviewed ({d.status})")
    d.status = "RELEASED" if body.outcome == "RELEASE" else "CONFIRMED_SCAM"
    d.review_outcome, d.review_note, d.reviewed_at = body.outcome, body.note or None, datetime.now(UTC)
    log.info("hold_reviewed", decision_id=decision_id, outcome=body.outcome)
    return to_response(d, _payee_names(session, {d.payee_id}).get(d.payee_id))


# Customers --------------------------------------------------------------------------------------------


@router.get("/customers", tags=["customers"])
def list_customers(session: SessionDep, limit: int = Query(20, ge=1, le=100)) -> list[dict]:
    """Customers with the most recent activity, for the scoring form."""
    rows = session.execute(
        select(Decision.customer_id, func.max(Decision.event_ts).label("last"))
        .group_by(Decision.customer_id)
        .order_by(desc("last"))
        .limit(limit)
    ).all()
    customers = {
        c.customer_id: c
        for c in session.execute(
            select(Customer).where(Customer.customer_id.in_([r[0] for r in rows]))
        ).scalars()
    }
    return [
        {"customer_id": r[0], "display_name": customers[r[0]].display_name, "last_payment": as_utc(r[1])}
        for r in rows
        if r[0] in customers
    ]


@router.get("/customers/{customer_id}", tags=["customers"])
def get_customer(customer_id: str, session: SessionDep, limit: int = Query(40, ge=1, le=200)) -> dict:
    c = session.get(Customer, customer_id)
    if c is None:
        raise HTTPException(status_code=404, detail="Customer not found")
    rows = (
        session.execute(
            select(Decision)
            .where(Decision.customer_id == customer_id)
            .order_by(desc(Decision.event_ts))
            .limit(limit)
        )
        .scalars()
        .all()
    )
    names = _payee_names(session, {r.payee_id for r in rows})
    from ..sim.typologies import AGE_BANDS

    return {
        "customer_id": c.customer_id,
        "display_name": c.display_name,
        "age_band": AGE_BANDS[c.age_band],
        "vulnerable": c.vulnerable,
        "customer_since": datetime.fromtimestamp(c.tenure_start, UTC).date().isoformat(),
        "payments": [
            {
                "decision_id": r.decision_id,
                "created_at": as_utc(r.event_ts),
                "amount": float(r.amount),
                "payee_id": r.payee_id,
                "payee_name": names.get(r.payee_id),
                "action": r.action,
                "probability": r.probability,
            }
            for r in rows
        ],
    }


@router.get("/clock", tags=["meta"])
def clock(session: SessionDep) -> dict:
    """Latest payment time in the ledger. The demo data is historical, so the UI scores new payments
    just after this point rather than at today's date."""
    latest = session.execute(select(func.max(Decision.event_ts))).scalar_one()
    return {"latest_event": as_utc(latest)}


@router.get("/stats/daily", tags=["meta"])
def daily_stats(session: SessionDep, days: int = Query(35, ge=1, le=120)) -> list[dict]:
    day_col = (
        func.date_trunc("day", Decision.event_ts)
        if session.get_bind().dialect.name == "postgresql"
        else func.date(Decision.event_ts)
    )
    rows = session.execute(
        select(day_col.label("d"), Decision.action, func.count(), func.sum(Decision.amount))
        .group_by("d", Decision.action)
        .order_by(desc("d"))
    ).all()
    out: dict[str, dict] = {}
    for d, action, n, total in rows:
        key = d.date().isoformat() if isinstance(d, datetime) else str(d)
        entry = out.setdefault(key, {"date": key, "ALLOW": 0, "WARN": 0, "HOLD": 0, "amount": 0.0})
        entry[action] = int(n)
        entry["amount"] += float(total or 0)
    return sorted(out.values(), key=lambda e: e["date"])[-days:]


# Model, policy and monitoring --------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _report(path: str) -> dict:
    return json.loads(Path(path).read_text())


@lru_cache(maxsize=2)
def _predictions(directory: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = Path(directory)
    return pd.read_parquet(d / "calibration_predictions.parquet"), pd.read_parquet(
        d / "test_predictions.parquet"
    )


@router.get("/model", tags=["model"])
def model_card(request: Request) -> dict:
    bundle: ModelBundle = request.app.state.scorer.bundle
    report = _report(str(request.app.state.settings.artefact_dir / "report" / "evaluation.json"))
    return {
        "version": bundle.version,
        "trained_at": bundle.metadata["trained_at"],
        "windows": bundle.metadata["windows"],
        "params": bundle.metadata["params"],
        "policy": bundle.metadata["policy"],
        "data": report["data"],
        "models": report["models"],
        "periods": report["periods"],
        "by_typology": report["by_typology"],
        "curves": report["curves"],
        "importance": report["importance"][:20],
        "typology_model": report["typology_model"],
        "policy_comparison": report["policy"]["comparison"],
        "weekly_no_intervention": report["policy"]["weekly_no_intervention"],
        "selection": report["selection"],
    }


@router.get("/policy", tags=["policy"])
def policy(request: Request) -> dict:
    return request.app.state.scorer.bundle.metadata["policy"]


@router.post(
    "/policy/what-if",
    tags=["policy"],
    summary="Refit the policy with different assumptions and evaluate it on the test window",
)
def policy_what_if(body: PolicyWhatIf, request: Request) -> dict:
    bundle: ModelBundle = request.app.state.scorer.bundle
    base = bundle.policy.config
    changes = {k: v for k, v in body.model_dump().items() if v is not None and not k.endswith("_scale")}
    if body.warn_stop_scale is not None:
        changes["warn_stop"] = {k: min(v * body.warn_stop_scale, 1.0) for k, v in base.warn_stop.items()}
    if body.hold_stop_scale is not None:
        changes["hold_stop"] = {k: min(v * body.hold_stop_scale, 1.0) for k, v in base.hold_stop.items()}
    cfg: PolicyConfig = base.updated(**changes)
    cal, test = _predictions(str(request.app.state.settings.artefact_dir / "report"))
    windows = bundle.metadata["windows"]
    n_cal = windows["calibration_days"][1] - windows["calibration_days"][0] + 1
    n_test = windows["test_days"][1] - windows["test_days"][0] + 1
    pi_cols = [f"pi_{t}" for t in TYPOLOGY_NAMES]

    def arrays(f: pd.DataFrame) -> dict[str, np.ndarray]:
        return {
            "p": f["p"].to_numpy(),
            "pi": f[pi_cols].to_numpy(),
            "amount": f["amount"].to_numpy(),
            "vulnerable": f["vulnerable"].to_numpy(),
            "rules": f["rules"].to_numpy(),
            "is_scam": f["is_scam"].to_numpy(),
            "typology_index": f["typology_index"].to_numpy(),
            "day": f["day"].to_numpy(),
        }

    c, t = arrays(cal), arrays(test)
    try:
        state, info = fit_policy(cfg, c["p"], c["pi"], c["amount"], c["vulnerable"], c["is_scam"], n_cal)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "config": cfg.to_dict(),
        "fitted": info,
        "comparison": compare_policies(state, c, t, n_cal, n_test),
    }


@router.get("/monitoring", tags=["monitoring"])
def monitoring(session: SessionDep) -> dict:
    snap = session.execute(
        select(MonitoringSnapshot).order_by(desc(MonitoringSnapshot.id)).limit(1)
    ).scalar_one_or_none()
    if snap is None:
        raise HTTPException(
            status_code=404, detail="No monitoring snapshot yet. POST /api/v1/monitoring/refresh"
        )
    return snap.payload


@router.post("/monitoring/refresh", tags=["monitoring"])
def monitoring_refresh(session: SessionDep, scorer: ScorerDep) -> dict:
    snap = refresh(session, scorer.bundle)
    return {"id": snap.id, "created_at": snap.created_at}


# Operations -------------------------------------------------------------------------------------------


@ops.get("/healthz", tags=["ops"])
def healthz() -> dict:
    return {"status": "ok"}


@ops.get("/readyz", tags=["ops"])
def readyz(request: Request) -> dict:
    try:
        with request.app.state.db.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:  # pragma: no cover - depends on infrastructure
        raise HTTPException(status_code=503, detail="Database unavailable") from exc
    return {"status": "ready", "model_version": request.app.state.scorer.bundle.version}


@ops.get("/metrics", tags=["ops"])
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
