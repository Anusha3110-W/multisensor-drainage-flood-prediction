"""Dataset loading utilities with strict synthetic vs. experimental isolation.

Prevents accidentally mixing simulated testing data with real laboratory
experimental sensor data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

from backend.config import Settings, settings
from dataset.schema import derive_future_flood_targets, validate_dataset_schema


def load_dataset(
    source: str | None = None,
    csv_path: Path | None = None,
    cfg: Settings = settings,
    require_targets: bool = True,
    derive_targets_if_missing: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Load either the synthetic OR experimental CSV dataset cleanly.

    Args:
        source: `'synthetic'` or `'experimental'`. Defaults to `cfg.data_source_mode`.
        csv_path: Optional override path for the CSV file.
        cfg: Application configuration settings.
        require_targets: Whether target columns must be present and valid.
        derive_targets_if_missing: If True and `flood_within_horizon` or
            `time_to_critical` are missing/empty in an experimental CSV, derive them
            from actual future `upstream_water_level` outcomes per `experiment_id`.

    Returns:
        Tuple of `(dataframe, provenance_metadata)`.

    Raises:
        ValueError: If `source` is invalid or simulated data is found inside an
            experimental dataset.
        FileNotFoundError: If the requested CSV does not exist.
    """
    resolved_source = (source or cfg.data_source_mode).strip().lower()
    if resolved_source not in ("synthetic", "experimental"):
        raise ValueError(
            f"Dataset source must be 'synthetic' or 'experimental', got '{resolved_source}'."
        )

    if csv_path is not None:
        target_path = Path(csv_path)
    elif resolved_source == "experimental":
        target_path = cfg.experimental_dataset_path
    else:
        target_path = cfg.synthetic_dataset_path

    if not target_path.exists():
        if resolved_source == "experimental":
            raise FileNotFoundError(
                f"Experimental dataset not found at '{target_path}'. "
                "Place your real hardware/lab CSV there (matching "
                "'dataset/experimental/experimental_template.csv') or set "
                "DATA_SOURCE_MODE=synthetic for software testing."
            )
        raise FileNotFoundError(
            f"Synthetic dataset not found at '{target_path}'. "
            "Run 'python -m dataset.generate_synthetic' first."
        )

    df = pd.read_csv(target_path)

    # Guard against accidentally loading simulated rows as experimental data
    if resolved_source == "experimental" and "data_source" in df.columns:
        simulated_mask = df["data_source"].astype(str).str.contains("SIMULATED", case=False, na=False)
        if simulated_mask.any():
            raise ValueError(
                "Detected SIMULATED rows inside an experimental dataset load. "
                "Synthetic and experimental datasets must never be mixed."
            )

    if derive_targets_if_missing and (
        "flood_within_horizon" not in df.columns
        or df["flood_within_horizon"].isna().any()
        or "time_to_critical" not in df.columns
    ):
        df = derive_future_flood_targets(
            df=df,
            critical_water_level_cm=cfg.critical_water_level_cm,
            flood_horizon_minutes=cfg.flood_horizon_minutes,
        )

    summary = validate_dataset_schema(df, require_targets=require_targets)

    sidecar_meta_path = target_path.with_suffix(".metadata.json")
    sidecar_meta: Dict[str, object] = {}
    if sidecar_meta_path.exists():
        sidecar_meta = json.loads(sidecar_meta_path.read_text(encoding="utf-8"))

    is_simulated = resolved_source == "synthetic"
    metadata: Dict[str, object] = {
        "source": resolved_source,
        "csv_path": str(target_path),
        "is_simulated": is_simulated,
        "provenance_label": "DEMONSTRATION_ONLY" if is_simulated else "EXPERIMENTAL",
        "num_rows": summary["num_rows"],
        "num_experiments": summary["num_experiments"],
        "sidecar_metadata": sidecar_meta,
    }
    return df, metadata
