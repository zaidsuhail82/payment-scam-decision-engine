import math

import numpy as np

from interdict.features.build import build_feature_table, events_from_frame, profiles_from_customers
from interdict.features.engine import (
    FANIN_CAP,
    CustomerState,
    FeatureEngine,
    PayeeState,
    compute_features,
    reference_flags,
    update_state,
)
from interdict.features.schema import FEATURES, PaymentEvent
from interdict.sim.generator import SimConfig, simulate

F = {name: i for i, name in enumerate(FEATURES)}
DAY = 86_400.0


def event(ts: float, customer: str = "C1", payee: str = "P1", amount: float = 100.0, **kw) -> PaymentEvent:
    base = dict(
        payment_id=f"x{ts}",
        ts=ts,
        customer_id=customer,
        payee_id=payee,
        amount=amount,
        balance_before=1000.0,
        channel="mobile",
        device_known=True,
        active_call=False,
        remote_access=False,
        session_seconds=60.0,
        confirm_dwell_seconds=4.0,
        payee_added_seconds_before=None,
        cop_result=None,
        reference="",
        payee_confidence=None,
    )
    base.update(kw)
    return PaymentEvent(**base)


def engine() -> FeatureEngine:
    return FeatureEngine({f"C{i}": (2, False, 0.0) for i in range(1, 400)})


def test_first_and_repeat_payment_to_a_payee():
    e = engine()
    first = e.process(event(1_000.0, amount=100.0, cop_result="NO_MATCH", payee_added_seconds_before=120))
    second = e.process(event(2_000.0, amount=250.0))
    assert first[F["is_new_payee"]] == 1.0 and first[F["pair_recent_count"]] == 0.0
    assert first[F["cop_no_match"]] == 1.0
    assert second[F["is_new_payee"]] == 0.0 and math.isclose(
        second[F["pair_recent_count"]], 1.0, rel_tol=1e-3
    )
    assert math.isclose(second[F["pair_escalation"]], 2.5)
    # The Confirmation of Payee result from set-up carries over to later payments.
    assert second[F["cop_no_match"]] == 1.0
    assert math.isnan(second[F["payee_added_minutes_log"]])


def test_windows_expire():
    e = engine()
    e.process(event(0.0, payee="A"))
    e.process(event(3_600.0, payee="B"))
    inside = e.process(event(2 * DAY, payee="C"))
    later = e.process(event(9 * DAY, payee="D"))
    assert inside[F["cust_new_payees_7d"]] == 2.0
    assert inside[F["cust_payments_24h"]] == 0.0
    assert later[F["cust_new_payees_7d"]] == 1.0  # only payee C is within the last 7 days


def test_payee_fanin_and_first_payer_share():
    e = engine()
    for i in range(1, 6):
        e.process(event(i * 60.0, customer=f"C{i}", payee="MULE"))
    row = e.process(event(400.0, customer="C9", payee="MULE"))
    assert row[F["payee_fanin_7d"]] == 5.0
    assert row[F["payee_first_payer_share_7d"]] == 1.0


def test_fanin_state_is_bounded():
    e = engine()
    for i in range(1, FANIN_CAP + 50):
        e.process(event(float(i), customer=f"C{i % 399 + 1}", payee="BILLER"))
    bucket = next(iter(e.payee("BILLER").days.values()))
    assert len(bucket[0]) <= FANIN_CAP


def test_compute_features_does_not_mutate_state():
    cs, ps = CustomerState("C1", 2, False, 0.0), PayeeState("P1")
    update_state(event(10.0), cs, ps)
    before = (cs.to_dict().copy(), ps.to_dict().copy())
    compute_features(event(20.0), cs, ps)
    assert cs.to_dict()["n"] == before[0]["n"] and ps.to_dict()["days"] == before[1]["days"]


def test_state_round_trip_gives_identical_features():
    e = engine()
    for i in range(5):
        e.process(event(i * 1000.0, payee=f"P{i % 2}", amount=50.0 + i))
    probe = event(9_000.0, payee="P1", amount=400.0)
    direct = compute_features(probe, e.customer("C1"), e.payee("P1"))
    cs = CustomerState.from_dict(e.customer("C1").to_dict())
    ps = PayeeState.from_dict(e.payee("P1").to_dict())
    assert np.allclose(direct, compute_features(probe, cs, ps), equal_nan=True)


def test_replay_has_no_lookahead():
    """Features for payment i must equal features computed from payments 0..i-1 only."""
    r = simulate(
        SimConfig(
            n_customers=200,
            days=20,
            seed=4,
            scam_journeys_per_day=1.0,
            mule_pool=100,
            trader_pool=20,
            concept_drift_day=15,
            telemetry_shift_day=18,
        )
    )
    table, _ = build_feature_table(r.payments, r.customers)
    events = list(events_from_frame(r.payments))
    rng = np.random.default_rng(0)
    for i in rng.choice(len(events), size=15, replace=False):
        fresh = FeatureEngine(profiles_from_customers(r.customers))
        for ev in events[:i]:
            fresh.process(ev)
        expected = compute_features(
            events[i], fresh.customer(events[i].customer_id), fresh.payee(events[i].payee_id)
        )
        assert np.allclose(table.iloc[i].to_numpy(), expected, equal_nan=True)


def test_reference_flags():
    flags = reference_flags("SAFE ACCOUNT")
    assert flags["ref_safe"] == 1.0 and flags["ref_empty"] == 0.0
    assert reference_flags("")["ref_empty"] == 1.0
    assert reference_flags("btc wallet")["ref_crypto"] == 1.0
