import pandas as pd

from interdict.sim.generator import SimConfig, simulate
from interdict.sim.typologies import TYPOLOGY_NAMES

TINY = SimConfig(
    n_customers=300,
    days=30,
    seed=11,
    scam_journeys_per_day=2.0,
    mule_pool=200,
    trader_pool=30,
    concept_drift_day=20,
    drift_journeys_per_day=1.0,
    telemetry_shift_day=25,
)


def test_simulation_is_deterministic():
    a, b = simulate(TINY), simulate(TINY)
    pd.testing.assert_frame_equal(a.payments, b.payments)
    pd.testing.assert_frame_equal(a.labels, b.labels)


def test_ledger_is_well_formed():
    r = simulate(TINY)
    p, lab = r.payments, r.labels
    assert len(p) == len(lab)
    assert (p["payment_id"] == lab["payment_id"]).all()
    assert p["ts"].is_monotonic_increasing
    assert (p["amount"] > 0).all()
    assert (p["amount"] <= p["balance_before"]).all()
    assert p["reference"].str.len().max() <= 18
    assert set(p["cop_result"].dropna()) <= {"MATCH", "CLOSE_MATCH", "NO_MATCH", "UNAVAILABLE"}
    assert p["payment_id"].is_unique


def test_scams_cover_every_typology_and_drift_variant():
    r = simulate(TINY)
    scams = r.labels[r.labels["is_scam"]]
    assert set(scams["typology"]) == set(TYPOLOGY_NAMES)
    assert (scams["variant"] == "messaging").any()
    assert (
        (r.payments.loc[scams.index, "ts"] >= pd.Timestamp("2026-06-01", tz="UTC") + pd.Timedelta(days=20))
        .loc[scams["variant"] == "messaging"]
        .all()
    )
    reported = scams["reported_ts"].dropna()
    assert (reported >= r.payments.loc[reported.index, "ts"]).all()


def test_escalating_journeys_escalate_until_the_balance_runs_out():
    r = simulate(TINY)
    merged = r.payments.join(r.labels[["journey_id", "typology"]])
    slow = merged[merged["typology"].isin(["investment", "romance"])]
    ratios = []
    for _, g in slow.groupby("journey_id"):
        amounts, balances = g["amount"].to_numpy(), g["balance_before"].to_numpy()
        for i in range(1, len(g)):
            if amounts[i] < 0.95 * balances[i]:  # not capped by what the victim had left
                ratios.append(amounts[i] / amounts[i - 1])
    assert len(ratios) >= 5 and pd.Series(ratios).median() > 1.0
