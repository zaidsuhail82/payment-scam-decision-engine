import numpy as np
import pytest

from interdict.policy.conformal import calibrate_floor
from interdict.policy.costs import PolicyConfig, expected_costs, realised_costs, scam_loss
from interdict.policy.decide import PolicyState, decide
from interdict.policy.optimise import apply_daily_cap, fit_shadow_price, holds_per_day

CFG = PolicyConfig()
PI = np.full((1, 5), 0.2)


def test_intervention_never_weakens_as_risk_rises():
    p = np.linspace(0, 1, 401)
    pi = np.repeat(PI, len(p), axis=0)
    for amount in (20.0, 400.0, 5_000.0, 60_000.0):
        state = PolicyState(CFG, 0.0, 1.1)  # floor above 1 disables it
        actions, _, _ = decide(state, p, pi, np.full(len(p), amount), np.zeros(len(p), dtype=bool))
        assert (np.diff(actions) >= 0).all(), amount


def test_small_payments_are_not_held_and_large_risky_ones_are():
    state = PolicyState(CFG, 0.0, 1.1)
    small, _, _ = decide(state, np.array([0.9]), PI, np.array([15.0]), np.array([False]))
    large, _, _ = decide(state, np.array([0.5]), PI, np.array([8_000.0]), np.array([False]))
    assert small[0] != 2
    assert large[0] == 2


def test_risk_floor_upgrades_allow_to_warn():
    state = PolicyState(CFG, 0.0, 0.05)
    actions, _, floor = decide(
        state,
        np.array([0.06, 0.04]),
        np.repeat(PI, 2, axis=0),
        np.array([12.0, 12.0]),
        np.array([False, False]),
    )
    assert list(actions) == [1, 0]
    assert list(floor) == [True, False]


def test_loss_respects_cap_and_vulnerability():
    loss = scam_loss(CFG, np.array([100_000.0, 100.0, 100.0]), np.array([False, False, True]))
    assert loss[0] == pytest.approx(0.5 * 0.9 * 85_000 + 0.1 * 100_000)
    assert loss[2] > loss[1]


def test_expected_costs_are_linear_in_probability():
    c = expected_costs(
        CFG,
        np.array([0.0, 1.0]),
        np.repeat(PI, 2, axis=0),
        np.array([1000.0, 1000.0]),
        np.array([False, False]),
    )
    assert c[0, 0] == 0.0
    assert c[0, 2] == pytest.approx(CFG.review_cost + CFG.hold_friction)
    assert c[1, 0] > c[1, 1] > 0


def test_shadow_price_brings_holds_within_capacity():
    rng = np.random.default_rng(0)
    n, days = 20_000, 10
    p = rng.beta(0.3, 30, n)
    amount = rng.lognormal(6, 1.2, n)
    pi = np.repeat(PI, n, axis=0)
    vul = np.zeros(n, dtype=bool)
    cfg = CFG.updated(holds_per_day=5)
    assert holds_per_day(cfg, p, pi, amount, vul, days, 0.0) > 5
    mu = fit_shadow_price(cfg, p, pi, amount, vul, days)
    assert mu > 0
    assert holds_per_day(cfg, p, pi, amount, vul, days, mu) <= 5


def test_daily_cap_downgrades_in_time_order():
    actions = np.array([2, 2, 2, 0, 2, 2])
    day = np.array([0, 0, 0, 0, 1, 1])
    capped, n = apply_daily_cap(actions, day, 2)
    assert list(capped) == [2, 2, 1, 0, 2, 2]
    assert n == 1


def test_realised_costs_without_intervention_equal_the_loss():
    is_scam = np.array([1, 0, 1])
    amount = np.array([500.0, 80.0, 2000.0])
    vul = np.array([False, False, True])
    cost = realised_costs(CFG, np.zeros(3, dtype=int), is_scam, np.array([0, -1, 1]), amount, vul)
    assert cost[1] == 0
    assert cost[[0, 2]] == pytest.approx(scam_loss(CFG, amount, vul)[[0, 2]])


def test_conformal_risk_control_holds_on_exchangeable_data():
    rng = np.random.default_rng(1)
    alpha, misses = 0.1, []
    for _ in range(300):
        cal = rng.beta(2, 30, 150)
        new = rng.beta(2, 30, 400)
        rc = calibrate_floor(cal, np.ones(150, dtype=bool), alpha)
        misses.append((new < rc.threshold).mean())
    # The guarantee is on the expectation; 300 repetitions estimate it to about +/- 0.005.
    assert np.mean(misses) <= alpha + 0.01


def test_conformal_threshold_grows_with_alpha_and_ignores_already_intervened():
    p = np.random.default_rng(2).beta(2, 30, 200)
    low = calibrate_floor(p, np.ones(200, dtype=bool), 0.05).threshold
    high = calibrate_floor(p, np.ones(200, dtype=bool), 0.2).threshold
    assert high > low
    none_allowed = calibrate_floor(p, np.zeros(200, dtype=bool), 0.05)
    assert none_allowed.threshold == 1.0 and none_allowed.empirical_risk == 0.0


def test_conformal_rejects_unattainable_alpha():
    with pytest.raises(ValueError):
        calibrate_floor(np.array([0.1, 0.2]), np.array([True, True]), 0.1)
