import json

import numpy as np
import pandas as pd

from interdict.features.schema import FEATURES
from interdict.models.evaluate import at_alert_rate, expected_calibration_error
from interdict.models.explain import describe, reason_codes
from interdict.monitoring.drift import proportions, psi, reference_bins


def test_alert_rate_metrics_on_a_toy_ranking():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    score = np.array([0.9, 0.8, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    amount = np.array([100.0, 1, 300.0, 1, 1, 1, 1, 1, 1, 1])
    m = at_alert_rate(y, score, amount, 0.2)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["value_recall"] == 0.25


def test_ece_is_small_for_calibrated_scores():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.2, 50_000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.005
    assert expected_calibration_error(y, np.clip(p * 3, 0, 1)) > 0.05


def test_psi_detects_shift_and_counts_missing_values():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(20_000, 1))
    bins = reference_bins(ref, ["x"])
    same = proportions(rng.normal(size=20_000), bins["x"]["edges"])
    shifted = proportions(rng.normal(1.0, 1, 20_000), bins["x"]["edges"])
    assert psi(bins["x"]["props"], same) < 0.01
    assert psi(bins["x"]["props"], shifted) > 0.25
    with_nan = proportions(np.array([np.nan, 0.0, 1.0, np.nan]), bins["x"]["edges"])
    assert with_nan[-1] == 0.5 and with_nan.sum() == 1.0


def test_trained_bundle_is_consistent(bundle, pipeline):
    meta = json.loads((pipeline["artefacts"] / "model" / "metadata.json").read_text())
    assert meta["features"] == list(FEATURES)
    assert meta["version"] == bundle.version
    assert not list((pipeline["artefacts"] / "model").glob("*.pkl"))
    X = pd.read_parquet(pipeline["data"] / "features.parquet").to_numpy()[:500]
    raw = bundle.raw_score(X)
    p = bundle.calibrate(raw)
    assert ((p >= 0) & (p <= 1)).all()
    assert np.all(np.diff(bundle.calibrate(np.sort(raw))) >= -1e-12)  # calibration map is monotone
    assert np.allclose(bundle.typology_probs(X).sum(axis=1), 1.0)


def test_contributions_explain_the_margin_and_read_as_sentences(bundle, pipeline):
    X = pd.read_parquet(pipeline["data"] / "features.parquet").to_numpy()[:200]
    contrib = bundle.contributions(X)
    margin = bundle.booster.predict(X, raw_score=True)
    assert np.allclose(contrib.sum(axis=1), margin, atol=1e-6)
    i = int(np.argmax(margin))
    reasons = reason_codes(contrib[i], X[i], "safe account")
    assert reasons and all(r["text"] for r in reasons)
    assert all(r["contribution"] > 0 for r in reasons if r["direction"] == "increases_risk")


def test_describe_formats_values():
    values = {f: 0.0 for f in FEATURES}
    values.update(amount_to_balance=0.83, active_call=1.0, payee_confidence=float("nan"))
    assert describe("amount_to_balance", values) == "83% of the available balance"
    assert describe("active_call", values) == "Phone call active during the session"
    assert describe("payee_confidence", values) == "No external confidence score for this payee"
