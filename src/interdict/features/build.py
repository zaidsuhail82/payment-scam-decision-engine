"""Build the training table by replaying the ledger through the online feature code."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import pandas as pd

from ..sim.typologies import AGE_BANDS
from .engine import FeatureEngine
from .schema import FEATURES, PaymentEvent


def _opt(value: object) -> float | None:
    if value is None:
        return None
    v = float(value)
    return None if math.isnan(v) else v


def epoch_seconds(values: pd.Series) -> np.ndarray:
    """Seconds since the Unix epoch, whatever the stored datetime resolution (ns, us, ms or s)."""
    stamps = pd.to_datetime(values, utc=True)
    return (stamps - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()


def events_from_frame(payments: pd.DataFrame) -> Iterator[PaymentEvent]:
    ts = epoch_seconds(payments["ts"])
    cols = payments.to_dict("list")
    for i in range(len(payments)):
        yield PaymentEvent(
            payment_id=cols["payment_id"][i],
            ts=float(ts[i]),
            customer_id=cols["customer_id"][i],
            payee_id=cols["payee_id"][i],
            amount=float(cols["amount"][i]),
            balance_before=float(cols["balance_before"][i]),
            channel=cols["channel"][i],
            device_known=bool(cols["device_known"][i]),
            active_call=bool(cols["active_call"][i]),
            remote_access=bool(cols["remote_access"][i]),
            session_seconds=float(cols["session_seconds"][i]),
            confirm_dwell_seconds=float(cols["confirm_dwell_seconds"][i]),
            payee_added_seconds_before=_opt(cols["payee_added_seconds_before"][i]),
            cop_result=cols["cop_result"][i] if isinstance(cols["cop_result"][i], str) else None,
            reference=cols["reference"][i] or "",
            payee_confidence=_opt(cols["payee_confidence"][i]),
        )


def profiles_from_customers(customers: pd.DataFrame) -> dict[str, tuple[int, bool, float]]:
    band_index = {b: i for i, b in enumerate(AGE_BANDS)}
    tenure = epoch_seconds(customers["tenure_start"])
    return {
        cid: (band_index[band], bool(vul), float(t))
        for cid, band, vul, t in zip(
            customers["customer_id"], customers["age_band"], customers["vulnerable"], tenure, strict=True
        )
    }


def build_feature_table(
    payments: pd.DataFrame, customers: pd.DataFrame, engine: FeatureEngine | None = None
) -> tuple[pd.DataFrame, FeatureEngine]:
    """Replay ``payments`` (sorted by time) and return one feature row per payment."""
    engine = engine or FeatureEngine(profiles_from_customers(customers))
    rows = [engine.process(event) for event in events_from_frame(payments)]
    table = pd.DataFrame(np.asarray(rows, dtype=np.float64), columns=list(FEATURES))
    return table, engine
