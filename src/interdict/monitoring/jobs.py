"""Batch monitoring job: drift, decision volumes and outcome-based performance.

The job reads only what the bank would really have: decisions it made and scam reports received so
far. It never sees the simulator's ground truth, so recent weeks look incomplete, as they would in
production while reports are still arriving.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..features.schema import FEATURE_LABELS, FEATURES
from ..models.registry import ModelBundle
from ..service.db import Decision, MonitoringSnapshot, Outcome
from .drift import proportions, psi, score_proportions

TOP_FEATURES = 14


def build_snapshot(session: Session, bundle: ModelBundle) -> dict:
    rows = session.execute(
        select(
            Decision.payment_id,
            Decision.event_ts,
            Decision.amount,
            Decision.action,
            Decision.probability,
            Decision.features,
            Decision.capacity_downgraded,
            Decision.risk_floor_applied,
        )
    ).all()
    if not rows:
        return {"weeks": [], "features": [], "daily": [], "generated_at": datetime.now(UTC).isoformat()}
    frame = pd.DataFrame(
        rows,
        columns=[
            "payment_id",
            "event_ts",
            "amount",
            "action",
            "probability",
            "features",
            "capacity_downgraded",
            "risk_floor_applied",
        ],
    )
    frame["event_ts"] = pd.to_datetime(frame["event_ts"], utc=True)
    frame["amount"] = frame["amount"].astype(float)
    frame["date"] = frame["event_ts"].dt.floor("D")
    start = frame["date"].min()
    frame["week"] = ((frame["date"] - start).dt.days // 7).astype(int)
    X = np.array([[np.nan if v is None else v for v in f] for f in frame["features"]], dtype=float)

    outcomes = pd.DataFrame(
        session.execute(
            select(Outcome.payment_id, Outcome.is_scam, Outcome.typology, Outcome.reported_at)
        ).all(),
        columns=["payment_id", "is_scam", "typology", "reported_at"],
    )
    frame = frame.merge(outcomes, on="payment_id", how="left")
    frame["reported_scam"] = frame["is_scam"].eq(True)

    reference = bundle.metadata["reference"]
    importance_order = [f for f in FEATURES if f in reference["features"]]
    weeks = []
    for week, g in frame.groupby("week"):
        idx = g.index.to_numpy()
        psis = {
            f: psi(
                reference["features"][f]["props"],
                proportions(X[idx, FEATURES.index(f)], reference["features"][f]["edges"]),
            )
            for f in importance_order
        }
        scams = g[g["reported_scam"]]
        weeks.append(
            {
                "week": int(week) + 1,
                "start": g["date"].min().date().isoformat(),
                "payments": int(len(g)),
                "score_psi": psi(reference["score"], score_proportions(g["probability"].to_numpy())),
                "feature_psi": psis,
                "mean_probability": float(g["probability"].mean()),
                "reported_scams": int(len(scams)),
                "reported_scam_rate": float(len(scams) / len(g)),
                "reported_no_intervention_share": float((scams["action"] == "ALLOW").mean())
                if len(scams)
                else None,
                "reported_held_share": float((scams["action"] == "HOLD").mean()) if len(scams) else None,
                "reported_by_typology": scams.groupby("typology").size().astype(int).to_dict(),
                "missed_by_typology": scams[scams["action"] == "ALLOW"]
                .groupby("typology")
                .size()
                .astype(int)
                .to_dict(),
            }
        )

    peak = {f: max(w["feature_psi"][f] for w in weeks) for f in importance_order}
    ranked = sorted(importance_order, key=lambda f: peak[f], reverse=True)[:TOP_FEATURES]
    daily = []
    for date, g in frame.groupby("date"):
        daily.append(
            {
                "date": date.date().isoformat(),
                "payments": int(len(g)),
                "allow": int((g["action"] == "ALLOW").sum()),
                "warn": int((g["action"] == "WARN").sum()),
                "hold": int((g["action"] == "HOLD").sum()),
                "capacity_downgraded": int(g["capacity_downgraded"].sum()),
                "risk_floor": int(g["risk_floor_applied"].sum()),
                "reported_scams": int(g["reported_scam"].sum()),
            }
        )
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "model_version": bundle.version,
        "reference_scam_rate": reference["scam_rate"],
        "reference_window": bundle.metadata["windows"]["calibration_days"],
        "alpha": bundle.policy.config.alpha,
        "features": [{"feature": f, "label": FEATURE_LABELS[f], "peak_psi": peak[f]} for f in ranked],
        "weeks": weeks,
        "daily": daily,
    }


def refresh(session: Session, bundle: ModelBundle) -> MonitoringSnapshot:
    payload = build_snapshot(session, bundle)
    snap = MonitoringSnapshot(created_at=datetime.now(UTC), model_version=bundle.version, payload=payload)
    session.add(snap)
    session.flush()
    return snap
