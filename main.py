"""Unified command-line entry point for the Smart Drainage Monitoring System.

Provides simple commands to:
- generate-data : Create synthetic CSV data for initial software testing
- train         : Train and evaluate all Scikit-learn models
- serve         : Start the FastAPI backend and Chart.js dashboard
- mock-stream   : Stream simulated sensor readings without ESP32 hardware
- test          : Run the full automated pytest suite

Note: Never use bare '%' characters inside argparse help strings (Python 3.14
parses help strings as printf-style format templates).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import uvicorn

from backend.config import settings
from dataset.generate_synthetic import generate_synthetic_dataset
from integration.mock_sensor_sender import run_mock_sensor_stream
from training.run_all_training import run_training_pipeline


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Multisensor Drainage Failure Diagnosis and Early Flood Prediction System",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. generate-data
    gen_parser = subparsers.add_parser(
        "generate-data",
        help="Generate labeled synthetic drainage dataset (SIMULATION ONLY).",
    )
    gen_parser.add_argument("--steps", type=int, default=180, help="Steps per experiment run.")
    gen_parser.add_argument("--seed", type=int, default=42, help="Random seed.")

    # 2. train
    train_parser = subparsers.add_parser(
        "train",
        help="Train and evaluate all ML models using grouped experiment splitting.",
    )
    train_parser.add_argument(
        "--source",
        choices=["synthetic", "experimental"],
        default=None,
        help="Dataset source (defaults to DATA_SOURCE_MODE in .env).",
    )
    train_parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional explicit CSV dataset path.",
    )
    train_parser.add_argument("--seed", type=int, default=42, help="Random seed.")

    # 3. serve
    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the FastAPI backend and monitoring dashboard.",
    )
    serve_parser.add_argument("--host", default=settings.api_host, help="Bind host address.")
    serve_parser.add_argument("--port", type=int, default=settings.api_port, help="Bind TCP port.")
    serve_parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development.")

    # 4. mock-stream
    mock_parser = subparsers.add_parser(
        "mock-stream",
        help="Stream simulated sensor readings to FastAPI (MOCK SENSOR MODE).",
    )
    mock_parser.add_argument(
        "--url",
        default=f"http://{settings.api_host}:{settings.api_port}/api/sensor-data",
        help="FastAPI POST /api/sensor-data URL.",
    )
    mock_parser.add_argument(
        "--scenario",
        choices=["NORMAL", "RAINFALL_INDUCED", "BLOCKAGE_INDUCED", "FULL_DEMO"],
        default="FULL_DEMO",
        help="Simulated scenario to stream.",
    )
    mock_parser.add_argument("--steps", type=int, default=18, help="Number of readings to send.")
    mock_parser.add_argument(
        "--blockage",
        type=int,
        default=75,
        help="Blockage percentage (0-100) for BLOCKAGE_INDUCED or FULL_DEMO.",
    )
    mock_parser.add_argument("--delay", type=float, default=2.0, help="Seconds between HTTP POSTs.")

    # 5. test
    subparsers.add_parser("test", help="Run the full automated pytest suite.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute the requested CLI subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate-data":
        df, csv_path, meta_path = generate_synthetic_dataset(
            steps_per_run=args.steps,
            seed=args.seed,
        )
        print(f"[SIMULATION ONLY] Generated {len(df)} rows -> {csv_path}")
        print(f"Metadata -> {meta_path}")
        return 0

    if args.command == "train":
        report = run_training_pipeline(
            source=args.source,
            csv_path=args.csv,
            random_state=args.seed,
        )
        print(f"[{report['provenance']['provenance_label']}] Training complete.")
        print(f"Report saved -> {settings.models_dir / 'evaluation_report.md'}")
        return 0

    if args.command == "serve":
        uvicorn.run(
            "backend.app:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return 0

    if args.command == "mock-stream":
        run_mock_sensor_stream(
            endpoint_url=args.url,
            scenario=args.scenario,
            steps=args.steps,
            blockage_level=args.blockage,
            delay_seconds=args.delay,
        )
        return 0

    if args.command == "test":
        completed = subprocess.run([sys.executable, "-m", "pytest", "-v"], check=False)
        return completed.returncode

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
