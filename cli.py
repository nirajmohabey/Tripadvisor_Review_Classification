#!/usr/bin/env python3
"""CLI entry point for training, serving, and batch analysis."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from pipeline.config_loader import repo_root
from pipeline.orchestrator import run_training_pipeline


def _cmd_train(args: argparse.Namespace) -> int:
    root = repo_root()
    cfg = Path(args.config)
    if not cfg.is_file():
        cfg = root / args.config
    ds = Path(args.dataset).resolve() if args.dataset else None
    manifest = run_training_pipeline(cfg, dataset_path=ds, run_id=args.run_id, publish=args.publish)
    print("Run complete:", manifest["run_id"])
    print("Best model:", manifest["best_model"])
    print("Outputs:", manifest["outputs"])
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    host = args.host
    if host not in {"127.0.0.1", "::1", "localhost"} and (
        len(os.getenv("REVIEW_OPERATOR_TOKEN", "")) < 32 or not os.getenv("REVIEW_PUBLIC_ORIGIN", "").startswith("https://")
    ):
        raise SystemExit("Network serving requires REVIEW_OPERATOR_TOKEN and an HTTPS REVIEW_PUBLIC_ORIGIN")
    port = int(args.port)
    uvicorn.run("api.main:app", host=host, port=port, reload=bool(args.reload))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Review Intelligence System — NLP pipeline, evaluation, and insights",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Ingest, train models, evaluate, generate insights")
    p_train.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    p_train.add_argument("--dataset", default=None, help="CSV path (default: config sample_dataset)")
    p_train.add_argument("--run-id", default=None, dest="run_id", help="Optional unique run ID")
    p_train.add_argument("--publish", action="store_true", help="Promote the completed run to the dashboard")
    p_train.set_defaults(func=_cmd_train)

    p_serve = sub.add_parser("serve", help="Start API + dashboard (uvicorn)")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", default="8000")
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
