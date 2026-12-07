PY ?= python

.PHONY: install pipeline simulate features train seed serve web test test-pg lint docker

install:            ## Install the package with pipeline and development tools, and the web app's dependencies
	$(PY) -m pip install -e ".[dev,pipeline]"
	cd web && npm ci

pipeline: simulate features train   ## Rebuild data and model artefacts from scratch (about 6 minutes)

simulate:
	interdict simulate --out data/sim

features:
	interdict features --data data/sim

train:
	interdict train --data data/sim --out artefacts

seed:               ## Load the test window into PostgreSQL
	interdict seed --data data/sim

web:
	cd web && npm run build

serve:
	interdict serve --port 8000

test:               ## Python and web tests (uses SQLite)
	$(PY) -m pytest
	cd web && npm test && npm run typecheck

test-pg:            ## Include the PostgreSQL concurrency tests
	INTERDICT_TEST_DATABASE_URL=$${INTERDICT_TEST_DATABASE_URL:-postgresql+psycopg://interdict:interdict@localhost:5432/interdict_test} $(PY) -m pytest

lint:
	ruff check src tests app.py
	ruff format --check src tests app.py

docker:
	docker compose up --build
