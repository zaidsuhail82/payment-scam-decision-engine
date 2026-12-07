"""Feature definitions shared by training and serving."""

from __future__ import annotations

from dataclasses import dataclass

FEATURES: tuple[str, ...] = (
    # The payment itself
    "amount_log",
    "amount_to_balance",
    "is_new_payee",
    "payee_added_minutes_log",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    # Session telemetry from the banking app
    "channel_web",
    "device_known",
    "active_call",
    "remote_access",
    "session_seconds_log",
    "confirm_dwell_log",
    # Confirmation of Payee result recorded when the payee was set up
    "cop_match",
    "cop_close_match",
    "cop_no_match",
    "cop_unavailable",
    # Payment reference text
    "ref_safe",
    "ref_investment",
    "ref_crypto",
    "ref_fee",
    "ref_goods",
    "ref_personal",
    "ref_empty",
    # Customer behaviour before this payment
    "cust_amount_z",
    "cust_amount_to_max",
    "cust_payments_30d",
    "cust_payments_24h",
    "cust_outflow_24h_share",
    "cust_new_payees_7d",
    "cust_days_since_last",
    "cust_tenure_years",
    "cust_age_band",
    "cust_vulnerable",
    # This customer's history with this payee
    "pair_recent_count",
    "pair_recent_sum_log",
    "pair_escalation",
    "pair_days_since_first",
    # Intelligence about the receiving account
    "payee_confidence",
    "payee_fanin_7d",
    "payee_first_payer_share_7d",
    "payee_inflow_7d_log",
    "payee_first_seen_days",
)

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "payment": FEATURES[0:7],
    "session": FEATURES[7:13],
    "cop": FEATURES[13:17],
    "reference": FEATURES[17:24],
    "customer": FEATURES[24:34],
    "journey": FEATURES[34:38],
    "payee_intel": FEATURES[38:43],
}

FEATURE_LABELS: dict[str, str] = {
    "amount_log": "Payment amount",
    "amount_to_balance": "Share of balance sent",
    "is_new_payee": "First payment to this payee",
    "payee_added_minutes_log": "Minutes since payee was added",
    "hour_sin": "Time of day",
    "hour_cos": "Time of day",
    "is_weekend": "Weekend",
    "channel_web": "Web channel",
    "device_known": "Known device",
    "active_call": "Phone call active during session",
    "remote_access": "Remote access software detected",
    "session_seconds_log": "Session length",
    "confirm_dwell_log": "Time spent on the confirmation screen",
    "cop_match": "Confirmation of Payee: match",
    "cop_close_match": "Confirmation of Payee: close match",
    "cop_no_match": "Confirmation of Payee: no match",
    "cop_unavailable": "Confirmation of Payee: unavailable",
    "ref_safe": "Reference mentions a safe or secure account",
    "ref_investment": "Reference mentions investing",
    "ref_crypto": "Reference mentions crypto",
    "ref_fee": "Reference mentions a fee",
    "ref_goods": "Reference mentions goods or a deposit",
    "ref_personal": "Reference is personal (gift, travel, help)",
    "ref_empty": "Reference is empty",
    "cust_amount_z": "Amount compared with the customer's usual payments",
    "cust_amount_to_max": "Amount compared with the customer's largest payment",
    "cust_payments_30d": "Payments in the last 30 days",
    "cust_payments_24h": "Payments in the last 24 hours",
    "cust_outflow_24h_share": "Share of balance sent in the last 24 hours",
    "cust_new_payees_7d": "New payees in the last 7 days",
    "cust_days_since_last": "Days since the previous payment",
    "cust_tenure_years": "Customer tenure",
    "cust_age_band": "Customer age band",
    "cust_vulnerable": "Customer flagged as vulnerable",
    "pair_recent_count": "Recent payments to this payee",
    "pair_recent_sum_log": "Amount sent to this payee recently",
    "pair_escalation": "Increase on the last payment to this payee",
    "pair_days_since_first": "Days since the first payment to this payee",
    "payee_confidence": "External payee confidence score",
    "payee_fanin_7d": "Customers who paid this payee in the last 7 days",
    "payee_first_payer_share_7d": "First-time payers into this payee, 7 days",
    "payee_inflow_7d_log": "Money received by this payee in the last 7 days",
    "payee_first_seen_days": "Days since any customer first paid this payee",
}


@dataclass(slots=True)
class PaymentEvent:
    """An outbound payment as the sending bank sees it at the moment of decision."""

    payment_id: str
    ts: float  # seconds since the Unix epoch, UTC
    customer_id: str
    payee_id: str
    amount: float
    balance_before: float
    channel: str
    device_known: bool
    active_call: bool
    remote_access: bool
    session_seconds: float
    confirm_dwell_seconds: float
    payee_added_seconds_before: float | None
    cop_result: str | None
    reference: str
    payee_confidence: float | None
