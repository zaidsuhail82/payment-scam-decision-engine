"""Command line entry point: ``interdict <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _cmd_simulate(args: argparse.Namespace) -> None:
    from .sim.generator import SimConfig, save, simulate

    overrides = {
        k: v
        for k, v in {"n_customers": args.customers, "days": args.days, "seed": args.seed}.items()
        if v is not None
    }
    result = simulate(SimConfig(**overrides))
    save(result, args.out)
    print(
        json.dumps({"payments": len(result.payments), "scam_payments": int(result.labels["is_scam"].sum())})
    )


def _cmd_features(args: argparse.Namespace) -> None:
    from .features.build import build_feature_table
    from .sim.generator import load

    sim = load(args.data)
    table, _ = build_feature_table(sim.payments, sim.customers)
    table.to_parquet(Path(args.data) / "features.parquet", index=False)
    print(json.dumps({"rows": len(table), "features": table.shape[1]}))


def _cmd_train(args: argparse.Namespace) -> None:
    from .models.train import run

    report = run(args.data, args.out, args.policy, seed=args.seed)
    lgbm = report["models"]["lightgbm"]
    print(
        json.dumps(
            {
                "version": report["version"],
                "test_pr_auc": round(lgbm["pr_auc"], 4),
                "runtime_seconds": report["runtime_seconds"],
            }
        )
    )


def _settings(args: argparse.Namespace):
    from .config import Settings

    overrides = {
        k: v
        for k, v in {
            "database_url": getattr(args, "database_url", None),
            "artefact_dir": getattr(args, "artefacts", None),
        }.items()
        if v
    }
    return Settings(**overrides)


def _cmd_seed(args: argparse.Namespace) -> None:
    from .logs import configure_logging
    from .models.registry import ModelBundle
    from .service.db import Database
    from .service.seed import seed

    settings = _settings(args)
    configure_logging(settings.log_level, settings.log_json)
    summary = seed(
        Database(settings.database_url), ModelBundle.load(Path(settings.artefact_dir) / "model"), args.data
    )
    print(json.dumps(summary))


def _cmd_monitor(args: argparse.Namespace) -> None:
    from .models.registry import ModelBundle
    from .monitoring.jobs import refresh
    from .service.db import Database

    settings = _settings(args)
    db = Database(settings.database_url)
    with db.session() as session:
        snap = refresh(session, ModelBundle.load(Path(settings.artefact_dir) / "model"))
        print(json.dumps({"snapshot": snap.id}))


def _cmd_fingerprint(args: argparse.Namespace) -> None:
    from .sim.generator import fingerprint, load

    print(fingerprint(load(args.data)))


def _cmd_export_demo(args: argparse.Namespace) -> None:
    """Copy what the hosted demo needs to serve: the model bundle, the evaluation report, the policy
    inputs and the fingerprint of the ledger the model was trained on."""
    import shutil

    from .models import policy_inputs
    from .sim.generator import fingerprint, load

    src, out = Path(args.artefacts), Path(args.out)
    report = src / "report"
    if not (report / policy_inputs.ARCHIVE).exists():
        policy_inputs.from_parquet(report)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src / "model", out / "model")
    (out / "report").mkdir(parents=True)
    for name in ("evaluation.json", policy_inputs.ARCHIVE):
        shutil.copy2(report / name, out / "report" / name)
    (out / "data_fingerprint.txt").write_text(fingerprint(load(args.data)) + "\n")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(json.dumps({"out": str(out), "bytes": size}))


def _cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run(
        "interdict.service.app:create_app", factory=True, host=args.host, port=args.port, workers=args.workers
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="interdict", description="APP scam decision engine")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("simulate", help="generate the synthetic ledger")
    p.add_argument("--out", default="data/sim")
    p.add_argument("--customers", type=int, help="default 12000")
    p.add_argument("--days", type=int, help="default 180, including a 60-day warm-up")
    p.add_argument("--seed", type=int, help="default 7")
    p.set_defaults(func=_cmd_simulate)

    p = sub.add_parser("features", help="replay the ledger through the feature engine")
    p.add_argument("--data", default="data/sim")
    p.set_defaults(func=_cmd_features)

    p = sub.add_parser("train", help="train, calibrate, fit the policy and evaluate")
    p.add_argument("--data", default="data/sim")
    p.add_argument("--out", default="artefacts")
    p.add_argument("--policy", default="configs/policy.yaml")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("seed", help="load the test window into the database")
    p.add_argument("--data", default="data/sim")
    p.add_argument("--artefacts")
    p.add_argument("--database-url")
    p.set_defaults(func=_cmd_seed)

    p = sub.add_parser("monitor", help="recompute the monitoring snapshot")
    p.add_argument("--artefacts")
    p.add_argument("--database-url")
    p.set_defaults(func=_cmd_monitor)

    p = sub.add_parser("fingerprint", help="print a content hash of the simulated ledger")
    p.add_argument("--data", default="data/sim")
    p.set_defaults(func=_cmd_fingerprint)

    p = sub.add_parser("export-demo", help="copy the artefacts the hosted demo serves into demo/artefacts")
    p.add_argument("--artefacts", default="artefacts")
    p.add_argument("--data", default="data/sim")
    p.add_argument("--out", default="demo/artefacts")
    p.set_defaults(func=_cmd_export_demo)

    p = sub.add_parser("serve", help="run the API and web app")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--workers", type=int, default=1)
    p.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
