"""PostgreSQL behaviour that SQLite cannot show: row locks under concurrent requests."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest
from sqlalchemy import select

from interdict.service.db import CustomerStateRow

pytestmark = pytest.mark.postgres


def test_concurrent_payments_from_one_customer_are_serialised(pg_client):
    latest = datetime.fromisoformat(
        pg_client.get("/api/v1/clock").json()["latest_event"].replace("Z", "+00:00")
    )
    customer = pg_client.get("/api/v1/customers?limit=1").json()[0]["customer_id"]
    with pg_client.db.session() as s:
        n0 = s.execute(
            select(CustomerStateRow.state).where(CustomerStateRow.customer_id == customer)
        ).scalar_one()["n"]

    def send(i: int) -> int:
        body = {
            "payment_id": f"pg-concurrent-{i}",
            "created_at": (latest + timedelta(seconds=10 + i)).isoformat(),
            "customer_id": customer,
            "payee_id": f"PYCONC{i:06d}",
            "amount": "120.00",
            "currency": "GBP",
            "balance_before": "5000.00",
            "reference": "",
            "cop_result": "MATCH",
            "payee_added_seconds_before": 60,
            "session": {
                "channel": "mobile",
                "device_known": True,
                "active_call": False,
                "remote_access": False,
                "session_seconds": 90,
                "confirm_dwell_seconds": 4,
            },
        }
        return pg_client.post("/api/v1/payments/score", json=body).status_code

    with ThreadPoolExecutor(max_workers=8) as pool:
        codes = list(pool.map(send, range(16)))
    assert codes == [200] * 16
    with pg_client.db.session() as s:
        state = s.execute(
            select(CustomerStateRow.state).where(CustomerStateRow.customer_id == customer)
        ).scalar_one()
    # Every payment is folded into the customer's history exactly once: no lost updates.
    assert state["n"] == n0 + 16


def test_duplicate_payment_ids_racing_produce_one_decision(pg_client):
    latest = datetime.fromisoformat(
        pg_client.get("/api/v1/clock").json()["latest_event"].replace("Z", "+00:00")
    )
    customer = pg_client.get("/api/v1/customers?limit=2").json()[1]["customer_id"]
    body = {
        "payment_id": "pg-race-1",
        "created_at": (latest + timedelta(minutes=1)).isoformat(),
        "customer_id": customer,
        "payee_id": "PYRACE000001",
        "amount": "80.00",
        "currency": "GBP",
        "balance_before": "900.00",
        "session": {
            "channel": "web",
            "device_known": True,
            "active_call": False,
            "remote_access": False,
            "session_seconds": 60,
            "confirm_dwell_seconds": 3,
        },
    }
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: pg_client.post("/api/v1/payments/score", json=body), range(6)))
    ids = {r.json()["decision_id"] for r in results if r.status_code == 200}
    assert len(ids) == 1
