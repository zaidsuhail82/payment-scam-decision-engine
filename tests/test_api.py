from datetime import timedelta

import pytest
from sqlalchemy import select

from interdict.service.db import CustomerStateRow, Decision


def payment(client, payment_id: str, **overrides) -> dict:
    latest = client.get("/api/v1/clock").json()["latest_event"]
    customer = client.get("/api/v1/customers?limit=1").json()[0]["customer_id"]
    from datetime import datetime

    created = datetime.fromisoformat(latest.replace("Z", "+00:00")) + timedelta(minutes=5)
    body = {
        "payment_id": payment_id,
        "created_at": created.isoformat(),
        "customer_id": customer,
        "payee_id": "PYTEST000001",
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
    body.update(overrides)
    return body


def test_health_and_readiness(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    ready = client.get("/readyz").json()
    assert ready["status"] == "ready" and ready["model_version"].startswith("interdict-")


def test_seeded_ledger_is_queryable(client):
    page = client.get("/api/v1/decisions?limit=5").json()
    assert page["total"] > 1000 and len(page["items"]) == 5
    held = client.get("/api/v1/decisions?action=HOLD&limit=500").json()
    assert all(d["action"] == "HOLD" for d in held["items"])
    stats = client.get("/api/v1/stats/daily?days=10").json()
    assert len(stats) == 10 and all(s["ALLOW"] > 0 for s in stats)


def test_capacity_is_respected_in_seeded_data(client):
    cap = client.get("/api/v1/policy").json()["config"]["holds_per_day"]
    for day in client.get("/api/v1/stats/daily?days=15").json():
        assert day["HOLD"] <= cap


def test_scoring_persists_an_auditable_decision(client):
    r = client.post("/api/v1/payments/score", json=payment(client, "api-1"))
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["action"] in {"ALLOW", "WARN", "HOLD"}
    assert 0 <= d["probability"] <= 1
    assert set(d["expected_costs"]) == {"ALLOW", "WARN", "HOLD"}
    assert d["reasons"] and not d["replayed"]
    detail = client.get(f"/api/v1/decisions/{d['decision_id']}").json()
    assert detail["features"]["active_call"] == 1.0
    assert detail["request"]["reference"] == "safe account"


def test_repeated_payment_id_is_idempotent(client):
    body = payment(client, "api-idem")
    first = client.post("/api/v1/payments/score", json=body).json()
    with client.db.session() as s:
        n_before = s.execute(
            select(CustomerStateRow.state).where(CustomerStateRow.customer_id == body["customer_id"])
        ).scalar_one()["n"]
    second = client.post("/api/v1/payments/score", json=body)
    assert second.headers.get("Idempotent-Replayed") == "true"
    assert second.json()["decision_id"] == first["decision_id"] and second.json()["replayed"]
    with client.db.session() as s:
        n_after = s.execute(
            select(CustomerStateRow.state).where(CustomerStateRow.customer_id == body["customer_id"])
        ).scalar_one()["n"]
    assert n_after == n_before


@pytest.mark.parametrize(
    "override, field",
    [
        ({"amount": "-5.00"}, "amount"),
        ({"reference": "this reference is far too long"}, "reference"),
        ({"currency": "EUR"}, "currency"),
        ({"created_at": "2026-09-28T10:00:00"}, "created_at"),
        ({"cop_result": "MAYBE"}, "cop_result"),
        ({"unexpected": 1}, "unexpected"),
    ],
)
def test_invalid_requests_are_rejected(client, override, field):
    r = client.post("/api/v1/payments/score", json=payment(client, "api-bad", **override))
    assert r.status_code == 422
    assert r.headers["content-type"].startswith("application/problem+json")
    assert any(field in e["field"] for e in r.json()["detail"])


def test_unknown_customer_is_a_404(client):
    r = client.post("/api/v1/payments/score", json=payment(client, "api-unknown", customer_id="C999999"))
    assert r.status_code == 404


def test_review_flow(client):
    with client.db.session() as s:
        d = s.execute(
            select(Decision).where(Decision.action == "HOLD", Decision.status == "OPEN").limit(1)
        ).scalar_one()
        decision_id = d.decision_id
    r = client.post(
        f"/api/v1/decisions/{decision_id}/review", json={"outcome": "RELEASE", "note": "Verified."}
    )
    assert r.status_code == 200 and r.json()["status"] == "RELEASED"
    again = client.post(f"/api/v1/decisions/{decision_id}/review", json={"outcome": "CONFIRM_SCAM"})
    assert again.status_code == 409
    allowed = client.get("/api/v1/decisions?action=ALLOW&limit=1").json()["items"][0]["decision_id"]
    assert client.post(f"/api/v1/decisions/{allowed}/review", json={"outcome": "RELEASE"}).status_code == 409


def test_model_policy_and_monitoring_endpoints(client):
    card = client.get("/api/v1/model").json()
    assert {"rules", "logistic", "lightgbm"} <= set(card["models"])
    what_if = client.post("/api/v1/policy/what-if", json={"holds_per_day": 3, "alpha": 0.2}).json()
    assert what_if["config"]["holds_per_day"] == 3
    assert what_if["comparison"]["cost_policy"]["holds_per_day"] <= 3 + 1e-9
    assert client.post("/api/v1/policy/what-if", json={"alpha": 2}).status_code == 422
    assert client.post("/api/v1/monitoring/refresh").status_code == 200
    snap = client.get("/api/v1/monitoring").json()
    assert snap["weeks"] and snap["features"] and snap["refresh_enabled"]


def test_demo_mode_turns_off_monitoring_refresh(client):
    settings = client.app.state.settings
    settings.demo_mode = True
    try:
        assert client.post("/api/v1/monitoring/refresh").status_code == 403
        assert client.get("/api/v1/monitoring").json()["refresh_enabled"] is False
    finally:
        settings.demo_mode = False


def test_metrics_endpoint_counts_decisions(client):
    client.post("/api/v1/payments/score", json=payment(client, "api-metrics"))
    text = client.get("/metrics").text
    assert "interdict_decisions_total" in text and "interdict_scoring_seconds" in text
