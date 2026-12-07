"""Hosted demo: settings from a provider's DATABASE_URL, Neon's pooled endpoint, the committed demo
artefacts and the Vercel entry point."""

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from interdict.config import Settings, get_settings
from interdict.models import policy_inputs
from interdict.service.db import postgres_connect_args

ROOT = Path(__file__).resolve().parents[1]
NEON = "ep-quiet-sun-123456{}.eu-west-2.aws.neon.tech/neondb?sslmode=require&channel_binding=require"


def test_database_url_accepts_a_provider_link(monkeypatch):
    monkeypatch.delenv("INTERDICT_DATABASE_URL", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:secret@" + NEON.format("-pooler"))
    assert Settings(_env_file=None).database_url.startswith("postgresql+psycopg://user:secret@ep-")

    monkeypatch.setenv("INTERDICT_DATABASE_URL", "postgres://a:b@localhost/x")
    assert Settings(_env_file=None).database_url == "postgresql+psycopg://a:b@localhost/x"


def test_pooled_endpoint_gets_pgbouncer_safe_connection_arguments():
    pooled = postgres_connect_args("postgresql+psycopg://u:p@" + NEON.format("-pooler"))
    direct = postgres_connect_args("postgresql+psycopg://u:p@" + NEON.format(""))
    assert pooled == {"prepare_threshold": None}
    assert direct == {"options": "-c timezone=UTC"}


def test_policy_inputs_archive_matches_the_parquet_files(pipeline):
    report = pipeline["artefacts"] / "report"
    from_archive = policy_inputs.load(report)
    for window, arrays in zip(policy_inputs.WINDOWS, from_archive, strict=True):
        frame = policy_inputs.arrays_from_frame(pd.read_parquet(report / f"{window}_predictions.parquet"))
        for name, values in frame.items():
            np.testing.assert_array_equal(arrays[name], values)


def test_committed_demo_artefacts_are_complete():
    demo = ROOT / "demo" / "artefacts"
    for name in ("model.txt", "typology.txt", "calibration.json", "metadata.json"):
        assert (demo / "model" / name).is_file()
    assert (demo / "report" / "evaluation.json").is_file()
    assert (demo / "report" / policy_inputs.ARCHIVE).is_file()
    assert len((demo / "data_fingerprint.txt").read_text().strip()) == 16


def test_vercel_entry_point_serves_the_demo(monkeypatch, tmp_path):
    # app.py only fills in defaults, so setting every variable here keeps the environment clean for
    # other tests: monkeypatch restores them afterwards.
    env = {
        "INTERDICT_DATABASE_URL": f"sqlite:///{tmp_path / 'demo.db'}",
        "INTERDICT_ARTEFACT_DIR": str(ROOT / "demo" / "artefacts"),
        "INTERDICT_WEB_DIR": str(tmp_path / "no-web"),
        "INTERDICT_POLICY_PATH": str(ROOT / "configs" / "policy.yaml"),
        "INTERDICT_DEMO_MODE": "true",
        "INTERDICT_DB_POOL_SIZE": "2",
        "INTERDICT_CORS_ORIGINS": "[]",
        "INTERDICT_LOG_LEVEL": "WARNING",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    try:
        app = runpy.run_path(str(ROOT / "app.py"))["app"]
        with TestClient(app) as client:
            assert client.get("/healthz").json() == {"status": "ok"}
            assert client.get("/api/v1/model").json()["version"].startswith("interdict-")
            assert client.post("/api/v1/policy/what-if", json={"holds_per_day": 4}).status_code == 200
            refresh = client.post("/api/v1/monitoring/refresh")
            assert refresh.status_code == 403
            assert refresh.headers["content-type"].startswith("application/problem+json")
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize("seed", [11])
def test_fingerprint_ignores_file_format_but_not_content(seed, tmp_path):
    from interdict.sim.generator import SimConfig, fingerprint, load, save, simulate

    cfg = SimConfig(
        n_customers=200,
        days=20,
        seed=seed,
        mule_pool=100,
        trader_pool=20,
        concept_drift_day=15,
        telemetry_shift_day=18,
    )
    result = simulate(cfg)
    save(result, tmp_path)
    assert fingerprint(load(str(tmp_path))) == fingerprint(result) == fingerprint(simulate(cfg))
    other = simulate(SimConfig(**{**cfg.__dict__, "seed": seed + 1}))
    assert fingerprint(other) != fingerprint(result)
