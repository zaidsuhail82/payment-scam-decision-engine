"""Training, calibration, policy fitting and evaluation.

Splits are by time, never at random: a model is always evaluated on payments made after the ones it
learned from. With the default 180-day simulation:

    days   0-59   warm-up: builds customer and payee history, never used for fitting or evaluation
    days  60-119  fit
    days 120-129  validation (early stopping and model selection)
    days 130-144  calibration (isotonic calibration, capacity price, conformal risk floor)
    days 145-179  test (concept drift from day 155, telemetry change from day 165)

After selection the chosen model is refitted on days 60-129 with the selected number of trees.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..features.schema import FEATURE_GROUPS, FEATURES
from ..monitoring.drift import reference_bins, score_proportions
from ..policy.costs import PolicyConfig
from ..policy.decide import decide
from ..policy.optimise import apply_daily_cap, compare_policies, fit_policy
from ..sim.generator import EPOCH, SimConfig, load
from ..sim.typologies import TYPOLOGY_NAMES
from . import policy_inputs
from .evaluate import (
    day_block_bootstrap,
    expected_calibration_error,
    pr_curve,
    reliability,
    summarise,
)
from .rules import rules_score

TEST_DAYS, CAL_DAYS, VALID_DAYS = 35, 15, 10


@dataclass(frozen=True)
class Windows:
    start: int
    fit_end: int
    valid_end: int
    cal_end: int
    end: int

    @classmethod
    def for_simulation(cls, cfg: SimConfig) -> Windows:
        cal_end = cfg.days - TEST_DAYS
        valid_end = cal_end - CAL_DAYS
        fit_end = valid_end - VALID_DAYS
        if fit_end - cfg.burn_in_days < 20:
            raise ValueError(
                "simulation too short for the burn-in and the train/validation/calibration/test windows"
            )
        return cls(cfg.burn_in_days, fit_end, valid_end, cal_end, cfg.days)


# Monotone constraints for features where the direction of risk is not in doubt. They keep the model
# consistent with how an investigator reasons and make the explanations easier to defend.
MONOTONE = {
    "amount_to_balance": 1,
    "active_call": 1,
    "remote_access": 1,
    "cop_no_match": 1,
    "cust_outflow_24h_share": 1,
    "payee_confidence": -1,
}

BASE_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "num_threads": 2,
    "deterministic": True,
    "force_row_wise": True,
}
GRID = [
    {"num_leaves": nl, "min_child_samples": mc, "scale_pos_weight": spw}
    for nl in (15, 31)
    for mc in (50, 200)
    for spw in (1.0, 10.0)
]


def _lgb_params(features: list[str], extra: dict, seed: int) -> dict:
    params = {**BASE_PARAMS, **extra, "seed": seed}
    params["monotone_constraints"] = [MONOTONE.get(f, 0) for f in features]
    return params


def _fit_lgb(
    X: np.ndarray,
    y: np.ndarray,
    features: list[str],
    extra: dict,
    seed: int,
    valid: tuple[np.ndarray, np.ndarray] | None = None,
    rounds: int = 2000,
) -> lgb.Booster:
    train_set = lgb.Dataset(X, y, feature_name=features, free_raw_data=False)
    params = _lgb_params(features, extra, seed)
    if valid is None:
        return lgb.train(params, train_set, num_boost_round=rounds)
    params["metric"] = "average_precision"
    valid_set = lgb.Dataset(valid[0], valid[1], reference=train_set)
    return lgb.train(
        params,
        train_set,
        num_boost_round=rounds,
        valid_sets=[valid_set],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )


def _select_lgb(
    X: np.ndarray, y: np.ndarray, day: np.ndarray, features: list[str], seed: int, w: Windows
) -> tuple[dict, int, list]:
    fit, val = (day >= w.start) & (day < w.fit_end), (day >= w.fit_end) & (day < w.valid_end)
    trials = []
    for extra in GRID:
        booster = _fit_lgb(X[fit], y[fit], features, extra, seed, valid=(X[val], y[val]))
        score = average_precision_score(y[val], booster.predict(X[val], num_iteration=booster.best_iteration))
        trials.append({**extra, "best_iteration": booster.best_iteration, "valid_pr_auc": float(score)})
    best = max(trials, key=lambda t: t["valid_pr_auc"])
    extra = {k: best[k] for k in ("num_leaves", "min_child_samples", "scale_pos_weight")}
    return extra, max(int(best["best_iteration"]), 50), trials


def _logistic(X: np.ndarray, y: np.ndarray, day: np.ndarray, w: Windows) -> tuple[object, float, list]:
    fit, val = (day >= w.start) & (day < w.fit_end), (day >= w.fit_end) & (day < w.valid_end)
    trials = []
    for c in (0.05, 0.2, 1.0):
        model = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(C=c, class_weight="balanced", max_iter=3000),
        )
        model.fit(X[fit], y[fit])
        trials.append(
            {
                "C": c,
                "valid_pr_auc": float(average_precision_score(y[val], model.predict_proba(X[val])[:, 1])),
            }
        )
    best_c = max(trials, key=lambda t: t["valid_pr_auc"])["C"]
    train = (day >= w.start) & (day < w.valid_end)
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=best_c, class_weight="balanced", max_iter=3000),
    )
    model.fit(X[train], y[train])
    return model, best_c, trials


def smoothed_isotonic(score: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Isotonic calibration with each block's rate shrunk by a Jeffreys prior.

    Plain isotonic regression returns exactly 0 or 1 for blocks that hold only genuine payments or
    only scams, which claims certainty that a few dozen calibration examples cannot support.
    Replacing each block's rate k/n with (k + 0.5) / (n + 1) keeps the map monotone and bounded
    away from 0 and 1.
    """
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(score, y)
    fitted = iso.predict(score)
    x, ys = iso.X_thresholds_.copy(), iso.y_thresholds_.copy()
    smoothed = ys.copy()
    for value in np.unique(ys):
        members = fitted == value
        n, k = members.sum(), y[members].sum()
        if n:
            smoothed[ys == value] = (k + 0.5) / (n + 1.0)
    return x, np.maximum.accumulate(smoothed)


def _mean_abs_shap(booster: lgb.Booster, X: np.ndarray, features: list[str]) -> list[dict]:
    contrib = booster.predict(X, pred_contrib=True)[:, :-1]
    mean_abs = np.abs(contrib).mean(axis=0)
    order = np.argsort(-mean_abs)
    return [{"feature": features[i], "mean_abs_shap": float(mean_abs[i])} for i in order]


def run(data_dir: str | Path, out_dir: str | Path, policy_path: str | Path, seed: int = 0) -> dict:
    started = time.time()
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    sim = load(str(data_dir))
    X_df = pd.read_parquet(data_dir / "features.parquet")
    X = X_df[list(FEATURES)].to_numpy(dtype=np.float64)
    features = list(FEATURES)
    payments, labels = sim.payments, sim.labels
    day = ((payments["ts"] - EPOCH).dt.total_seconds() // 86_400).astype(int).to_numpy()
    y = labels["is_scam"].astype(int).to_numpy()
    amount = payments["amount"].to_numpy()
    vulnerable_map = dict(zip(sim.customers["customer_id"], sim.customers["vulnerable"], strict=True))
    vulnerable = payments["customer_id"].map(vulnerable_map).astype(bool).to_numpy()
    typ_index = (
        labels["typology"].map({t: i for i, t in enumerate(TYPOLOGY_NAMES)}).fillna(-1).astype(int).to_numpy()
    )

    w = Windows.for_simulation(sim.config)
    drift_day = sim.config.concept_drift_day
    train = (day >= w.start) & (day < w.valid_end)
    cal = (day >= w.valid_end) & (day < w.cal_end)
    test = day >= w.cal_end

    # Baselines.
    rules = rules_score(X_df)
    logistic, best_c, lr_trials = _logistic(X, y, day, w)
    lr_score = logistic.predict_proba(X)[:, 1]

    # Gradient boosting: select on validation days, then refit on all training days.
    extra, n_trees, lgb_trials = _select_lgb(X, y, day, features, seed, w)
    booster = _fit_lgb(X[train], y[train], features, extra, seed, rounds=n_trees)
    raw = booster.predict(X)

    # Ablations: what each signal family is worth.
    ablations = {}
    for group in ("session", "payee_intel", "journey"):
        keep = [f for f in features if f not in FEATURE_GROUPS[group]]
        idx = [features.index(f) for f in keep]
        b = _fit_lgb(X[train][:, idx], y[train], keep, extra, seed, rounds=n_trees)
        ablations[f"without_{group}"] = b.predict(X[test][:, idx])

    # Isotonic calibration on the calibration window only.
    iso_x, iso_y = smoothed_isotonic(raw[cal], y[cal])
    p = np.interp(raw, iso_x, iso_y)
    lr_x, lr_y = smoothed_isotonic(lr_score[cal], y[cal])
    lr_p = np.interp(lr_score, lr_x, lr_y)

    # Typology model: which kind of scam this would be, if it is one. Trained on known scams.
    known = (day >= w.start) & (day < w.cal_end) & (y == 1)
    typ_params = {
        "objective": "multiclass",
        "num_class": len(TYPOLOGY_NAMES),
        "learning_rate": 0.05,
        "num_leaves": 7,
        "min_child_samples": 10,
        "feature_fraction": 0.8,
        "lambda_l2": 1.0,
        "verbose": -1,
        "num_threads": 2,
        "deterministic": True,
        "seed": seed,
    }
    typ_booster = lgb.train(
        typ_params, lgb.Dataset(X[known], typ_index[known], feature_name=features), num_boost_round=250
    )
    pi = typ_booster.predict(X)
    test_scam = test & (y == 1)
    typ_pred = pi[test_scam].argmax(axis=1)
    typology_eval = {
        "accuracy": float((typ_pred == typ_index[test_scam]).mean()),
        "labels": list(TYPOLOGY_NAMES),
        "confusion": confusion_matrix(
            typ_index[test_scam], typ_pred, labels=range(len(TYPOLOGY_NAMES))
        ).tolist(),
        "trained_on_scams": int(known.sum()),
    }

    # Model comparison on the test window.
    yt, at, dt = y[test], amount[test], day[test]
    scores = {"rules": rules[test], "logistic": lr_score[test], "lightgbm": raw[test]}
    intervals = day_block_bootstrap(yt, scores, dt, reps=300, seed=seed)
    models = {
        "rules": {"title": "Rule points", **summarise(yt, rules[test], at)},
        "logistic": {
            "title": "Logistic regression",
            **summarise(yt, lr_score[test], at, lr_p[test]),
            "ece_uncalibrated": expected_calibration_error(yt, lr_score[test]),
        },
        "lightgbm": {
            "title": "LightGBM",
            **summarise(yt, raw[test], at, p[test]),
            "ece_uncalibrated": expected_calibration_error(yt, raw[test]),
        },
    }
    for name in models:
        models[name]["pr_auc_ci"] = intervals[name]
    for name, s in ablations.items():
        models[f"lightgbm_{name}"] = {"title": f"LightGBM {name.replace('_', ' ')}", **summarise(yt, s, at)}

    periods = {}
    for label, mask in (
        ("before_drift", test & (day < drift_day)),
        ("after_drift", test & (day >= drift_day)),
    ):
        periods[label] = {
            name: float(average_precision_score(y[mask], s[mask[test]]))
            for name, s in (("rules", rules[test]), ("logistic", lr_score[test]), ("lightgbm", raw[test]))
        }
    k = max(int(round(test.sum() * 0.01)), 1)
    threshold = np.sort(raw[test])[::-1][k - 1]
    by_typology = []
    lab_test = labels[test].assign(hit=raw[test] >= threshold)
    for (typology, variant), g in lab_test[lab_test["is_scam"]].groupby(["typology", "variant"]):
        by_typology.append(
            {
                "typology": typology,
                "variant": variant,
                "payments": int(len(g)),
                "recall_at_1pct": float(g["hit"].mean()),
            }
        )

    # Policy: fit on the calibration window, compare on the test window.
    cfg = PolicyConfig.from_yaml(policy_path)
    n_cal_days, n_test_days = w.cal_end - w.valid_end, w.end - w.cal_end
    state, policy_info = fit_policy(cfg, p[cal], pi[cal], amount[cal], vulnerable[cal], y[cal], n_cal_days)
    cal_d = {
        "p": p[cal],
        "pi": pi[cal],
        "amount": amount[cal],
        "vulnerable": vulnerable[cal],
        "rules": rules[cal],
    }
    test_d = {
        "p": p[test],
        "pi": pi[test],
        "amount": at,
        "vulnerable": vulnerable[test],
        "rules": rules[test],
        "is_scam": yt,
        "typology_index": typ_index[test],
        "day": dt,
    }
    policies = compare_policies(state, cal_d, test_d, n_cal_days, n_test_days)
    actions, _, _ = decide(state, p[test], pi[test], at, vulnerable[test])
    actions, _ = apply_daily_cap(actions, dt, cfg.holds_per_day)
    weekly = []
    w_ = w
    for k in range(n_test_days // 7 + (n_test_days % 7 > 0)):
        mask = (dt - w_.cal_end) // 7 == k
        scam = mask & (yt == 1)
        weekly.append(
            {
                "week": k + 1,
                "first_day": int(w_.cal_end + 7 * k),
                "scams": int(scam.sum()),
                "no_intervention_share": float((actions[scam] == 0).mean()) if scam.any() else None,
            }
        )

    # Bundle for serving.
    version = "interdict-" + hashlib.sha256(booster.model_to_string().encode()).hexdigest()[:10]
    bundle = out_dir / "model"
    bundle.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(bundle / "model.txt"))
    typ_booster.save_model(str(bundle / "typology.txt"))
    (bundle / "calibration.json").write_text(json.dumps({"x": iso_x.tolist(), "y": iso_y.tolist()}))
    metadata = {
        "version": version,
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "features": features,
        "params": {**extra, "num_trees": n_trees, "monotone": MONOTONE},
        "windows": {
            "warm_up_days": [0, w.start - 1],
            "train_days": [w.start, w.valid_end - 1],
            "fit_days": [w.start, w.fit_end - 1],
            "validation_days": [w.fit_end, w.valid_end - 1],
            "calibration_days": [w.valid_end, w.cal_end - 1],
            "test_days": [w.cal_end, w.end - 1],
            "concept_drift_day": drift_day,
            "telemetry_shift_day": sim.config.telemetry_shift_day,
        },
        "policy": {"config": cfg.to_dict(), **policy_info},
        "metrics": {"test_pr_auc": models["lightgbm"]["pr_auc"], "test_ece": models["lightgbm"]["ece"]},
        "reference": {
            "features": reference_bins(X[cal], features),
            "score": score_proportions(p[cal]).tolist(),
            "scam_rate": float(y[cal].mean()),
        },
    }
    (bundle / "metadata.json").write_text(json.dumps(metadata, indent=2))

    # Predictions kept for the policy what-if endpoint and the evaluation notebook.
    report_dir = out_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    frames = {}
    for name, mask in (("calibration", cal), ("test", test)):
        frame = pd.DataFrame(
            {
                "day": day[mask],
                "amount": amount[mask],
                "vulnerable": vulnerable[mask],
                "is_scam": y[mask],
                "typology_index": typ_index[mask],
                "p": p[mask],
                "rules": rules[mask],
                **{f"pi_{t}": pi[mask][:, i] for i, t in enumerate(TYPOLOGY_NAMES)},
            }
        )
        frame.to_parquet(report_dir / f"{name}_predictions.parquet", index=False)
        frames[name] = frame
    policy_inputs.save(report_dir, frames)

    report = {
        "version": version,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "runtime_seconds": round(time.time() - started, 1),
        "simulation": asdict(sim.config),
        "data": {
            "payments": int(len(y)),
            "scam_payments": int(y.sum()),
            "splits": {
                name: {"payments": int(m.sum()), "scams": int(y[m].sum())}
                for name, m in (("train", train), ("calibration", cal), ("test", test))
            },
            "scams_by_typology": labels[labels["is_scam"]].groupby("typology").size().astype(int).to_dict(),
        },
        "selection": {
            "lightgbm": lgb_trials,
            "logistic": lr_trials,
            "chosen": {**extra, "num_trees": n_trees, "C": best_c},
        },
        "models": models,
        "periods": periods,
        "by_typology": by_typology,
        "curves": {
            "pr": {name: pr_curve(yt, s) for name, s in scores.items()},
            "reliability": {
                "lightgbm_raw": reliability(yt, raw[test]),
                "lightgbm_calibrated": reliability(yt, p[test]),
            },
        },
        "importance": _mean_abs_shap(booster, X[test][::5], features),
        "typology_model": typology_eval,
        "policy": {"fitted": policy_info, "comparison": policies, "weekly_no_intervention": weekly},
    }
    (report_dir / "evaluation.json").write_text(json.dumps(report, indent=2, default=float))
    return report
