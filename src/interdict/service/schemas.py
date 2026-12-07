"""Request and response models for the HTTP API."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Action = Literal["ALLOW", "WARN", "HOLD"]
CopResult = Literal["MATCH", "CLOSE_MATCH", "NO_MATCH", "UNAVAILABLE"]


class SessionSignals(BaseModel):
    model_config = ConfigDict(extra="forbid")

    channel: Literal["mobile", "web"]
    device_known: bool
    active_call: bool = Field(description="A phone call was active during the banking session.")
    remote_access: bool = Field(description="Remote access software was detected on the device.")
    session_seconds: float = Field(ge=0, le=86_400)
    confirm_dwell_seconds: float = Field(
        ge=0, le=3_600, description="Time on the payment confirmation screen."
    )


class PaymentRequest(BaseModel):
    """An outbound Faster Payment waiting for a decision."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "payment_id": "demo-0001",
                    "created_at": "2026-09-28T14:05:00Z",
                    "customer_id": "C100042",
                    "payee_id": "PY0A1B2C3D4E",
                    "amount": "2450.00",
                    "currency": "GBP",
                    "balance_before": "3100.00",
                    "reference": "safe account",
                    "cop_result": "NO_MATCH",
                    "payee_added_seconds_before": 240,
                    "session": {
                        "channel": "mobile",
                        "device_known": True,
                        "active_call": True,
                        "remote_access": False,
                        "session_seconds": 310,
                        "confirm_dwell_seconds": 18,
                    },
                }
            ]
        },
    )

    payment_id: str = Field(min_length=1, max_length=64, description="Idempotency key for the payment order.")
    created_at: datetime = Field(description="When the customer submitted the payment order.")
    customer_id: str = Field(min_length=1, max_length=16)
    payee_id: str = Field(min_length=1, max_length=16)
    amount: Decimal = Field(gt=0, le=1_000_000, decimal_places=2)
    currency: Literal["GBP"] = "GBP"
    balance_before: Decimal = Field(ge=0, decimal_places=2)
    reference: str = Field(
        default="", max_length=18, description="Faster Payments references are at most 18 characters."
    )
    cop_result: CopResult | None = Field(
        default=None, description="Confirmation of Payee result when the payee was added."
    )
    payee_added_seconds_before: float | None = Field(default=None, ge=0)
    payee_confidence: float | None = Field(
        default=None, ge=0, le=1000, description="External payee confidence score. Looked up if omitted."
    )
    session: SessionSignals

    @field_validator("created_at")
    @classmethod
    def _timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("created_at must include a timezone offset")
        return value


class Reason(BaseModel):
    feature: str
    label: str
    contribution: float
    direction: Literal["increases_risk", "reduces_risk"]
    text: str


class DecisionResponse(BaseModel):
    decision_id: str
    payment_id: str
    customer_id: str
    payee_id: str
    payee_name: str | None = None
    created_at: datetime
    scored_at: datetime
    amount: float
    action: Action
    probability: float = Field(description="Calibrated probability that the payment is a scam.")
    likely_typology: str
    typology_probs: dict[str, float]
    expected_costs: dict[str, float]
    reasons: list[Reason]
    warning_text: str | None
    risk_floor_applied: bool
    capacity_downgraded: bool
    model_version: str
    latency_ms: float
    status: str
    review_outcome: str | None = None
    review_note: str | None = None
    reviewed_at: datetime | None = None
    replayed: bool = Field(
        default=False, description="True when an earlier decision is returned for a repeated payment_id."
    )


class DecisionDetail(DecisionResponse):
    request: dict
    features: dict[str, float | None]


class DecisionPage(BaseModel):
    items: list[DecisionResponse]
    total: int
    limit: int
    offset: int


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["RELEASE", "CONFIRM_SCAM"]
    note: str = Field(default="", max_length=500)


class PolicyWhatIf(BaseModel):
    model_config = ConfigDict(extra="forbid")

    holds_per_day: int | None = Field(default=None, ge=0, le=500)
    alpha: float | None = Field(default=None, gt=0.005, lt=1)
    review_cost: float | None = Field(default=None, ge=0, le=500)
    hold_friction: float | None = Field(default=None, ge=0, le=500)
    warn_friction: float | None = Field(default=None, ge=0, le=100)
    customer_harm_weight: float | None = Field(default=None, ge=0, le=2)
    warn_stop_scale: float | None = Field(
        default=None, ge=0, le=3, description="Multiplies every warning stop rate (capped at 1)."
    )
    hold_stop_scale: float | None = Field(
        default=None, ge=0, le=3, description="Multiplies every hold stop rate (capped at 1)."
    )


class Problem(BaseModel):
    type: str = "about:blank"
    title: str
    status: int
    detail: str | None = None
