# API

The service publishes an OpenAPI schema at `/openapi.json` and interactive documentation at `/docs`.
Errors use `application/problem+json` with `type`, `title`, `status` and `detail`. Every response
carries an `X-Request-ID` header (taken from the request if supplied), which also appears in the logs.

## Score a payment

`POST /api/v1/payments/score`

```json
{
  "payment_id": "demo-0001",
  "created_at": "2026-11-28T14:05:00Z",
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
    "device_known": true,
    "active_call": true,
    "remote_access": false,
    "session_seconds": 310,
    "confirm_dwell_seconds": 18
  }
}
```

| Field | Rules |
|---|---|
| `payment_id` | Idempotency key, 1 to 64 characters. Repeating it returns the original decision with `Idempotent-Replayed: true` and does not update any state. |
| `created_at` | ISO 8601 with a timezone offset. |
| `amount` | Greater than 0, at most 1,000,000, two decimal places. |
| `currency` | `GBP` only. |
| `reference` | At most 18 characters, the Faster Payments limit. |
| `cop_result` | `MATCH`, `CLOSE_MATCH`, `NO_MATCH`, `UNAVAILABLE` or null. Only used for a payee's first payment; later payments reuse the result recorded at set-up. |
| `payee_confidence` | Optional, 0 to 1000. If omitted, the service looks the payee up in its directory, which stands in for an external intelligence service. |

Unknown fields are rejected. An unknown customer returns 404.

Response (abridged):

```json
{
  "decision_id": "3f0c…",
  "action": "HOLD",
  "probability": 0.62,
  "likely_typology": "impersonation",
  "typology_probs": {"impersonation": 0.97, "purchase": 0.01, "investment": 0.01, "romance": 0.0, "advance_fee": 0.01},
  "expected_costs": {"ALLOW": 1310.7, "WARN": 1063.1, "HOLD": 236.4},
  "reasons": [
    {"feature": "active_call", "label": "Phone call active during session", "contribution": 2.41,
     "direction": "increases_risk", "text": "Phone call active during the session"}
  ],
  "warning_text": "Your bank, the police or HMRC will never ask you to move money to a safe account…",
  "risk_floor_applied": false,
  "capacity_downgraded": false,
  "model_version": "interdict-…",
  "latency_ms": 9.8,
  "status": "OPEN"
}
```

## Decisions

| Method and path | Purpose |
|---|---|
| `GET /api/v1/decisions` | Filter by `action`, `status`, `day` and `customer_id`; sort by `priority` (expected cost avoided), `time` or `probability`; paginate with `limit` and `offset`. |
| `GET /api/v1/decisions/{id}` | The full audit record, including the request and the feature snapshot. |
| `POST /api/v1/decisions/{id}/review` | `{"outcome": "RELEASE" | "CONFIRM_SCAM", "note": "…"}`. Only open holds can be reviewed; anything else returns 409. |
| `GET /api/v1/customers/{id}` | Profile and recent payments. |
| `GET /api/v1/stats/daily` | Decisions per action per day. |
| `GET /api/v1/clock` | The latest payment time in the ledger (the demo data is historical). |

## Model, policy and monitoring

| Method and path | Purpose |
|---|---|
| `GET /api/v1/model` | Model card: version, windows, metrics, curves, importance, policy comparison. |
| `GET /api/v1/policy` | The fitted policy: cost assumptions, capacity price, risk floor. |
| `POST /api/v1/policy/what-if` | Refit the policy on the calibration window with different assumptions and evaluate it on the test window. Does not change the live policy. |
| `GET /api/v1/monitoring` | The latest monitoring snapshot. |
| `POST /api/v1/monitoring/refresh` | Recompute the snapshot from the decision log and the scam reports received so far. |

## Operations

| Path | Purpose |
|---|---|
| `GET /healthz` | Liveness. |
| `GET /readyz` | Database reachable and model loaded; returns the model version. |
| `GET /metrics` | Prometheus metrics: `interdict_decisions_total{action}` and the `interdict_scoring_seconds` histogram. |
