"""Shared fixtures. The pipeline fixtures run the real simulation, training and seeding code on a
smaller bank so the tests exercise the same paths as production."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from interdict.config import Settings
from interdict.features.build import build_feature_table
from interdict.models.registry import ModelBundle
from interdict.models.train import run as train
from interdict.service.app import create_app
from interdict.service.db import Database
from interdict.service.seed import seed
from interdict.sim.generator import SimConfig, save, simulate

ROOT = Path(__file__).resolve().parents[1]
SMALL = SimConfig(
    n_customers=1500,
    days=100,
    burn_in_days=10,
    seed=5,
    scam_journeys_per_day=3.0,
    mule_pool=900,
    trader_pool=80,
    concept_drift_day=75,
    drift_journeys_per_day=1.5,
    telemetry_shift_day=85,
)


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("pipeline")
    data, artefacts = base / "data", base / "artefacts"
    result = simulate(SMALL)
    save(result, str(data))
    table, _ = build_feature_table(result.payments, result.customers)
    table.to_parquet(data / "features.parquet", index=False)
    train(data, artefacts, ROOT / "configs" / "policy.yaml")
    return {"data": data, "artefacts": artefacts}


@pytest.fixture(scope="session")
def bundle(pipeline) -> ModelBundle:
    return ModelBundle.load(pipeline["artefacts"] / "model")


def _client(url: str, pipeline: dict[str, Path], bundle: ModelBundle, tmp: Path):
    db = Database(url)
    seed(db, bundle, str(pipeline["data"]))
    settings = Settings(
        database_url=url,
        artefact_dir=pipeline["artefacts"],
        web_dir=tmp / "no-web",
        log_json=True,
        log_level="WARNING",
    )
    app = create_app(settings=settings, bundle=bundle, db=db)
    return TestClient(app), db


@pytest.fixture(scope="module")
def client(pipeline, bundle, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sqlite")
    test_client, db = _client(f"sqlite:///{tmp / 'interdict.db'}", pipeline, bundle, tmp)
    with test_client as c:
        c.db = db
        yield c


@pytest.fixture(scope="module")
def pg_client(pipeline, bundle, tmp_path_factory):
    url = os.environ.get("INTERDICT_TEST_DATABASE_URL")
    if not url:
        pytest.skip("INTERDICT_TEST_DATABASE_URL is not set")
    test_client, db = _client(url, pipeline, bundle, tmp_path_factory.mktemp("pg"))
    with test_client as c:
        c.db = db
        yield c
