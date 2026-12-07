"""Grouped dataset splitting utilities to prevent temporal data leakage.

In drainage monitoring, consecutive rows within one `experiment_id` are highly
correlated over time. Random row-level splitting would leak nearly identical
adjacent observations from the same run into both training and test sets, giving
artificially inflated accuracy. Grouping by `experiment_id` guarantees that an
entire experimental run belongs exclusively to train, validation, or test.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set, Tuple

import joblib
import numpy as np
import pandas as pd

from backend.config import Settings, settings
from backend.preprocessing import PreprocessingReport, preprocess_dataset
from dataset.loader import load_dataset


@dataclass(frozen=True)
class DatasetSplits:
    """Container holding non-overlapping train, validation, and test DataFrames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    @property
    def split_experiment_ids(self) -> Dict[str, Set[str]]:
        """Return experiment ID sets for each split."""
        return {
            "train": set(self.train["experiment_id"].astype(str).unique()),
            "val": set(self.val["experiment_id"].astype(str).unique()),
            "test": set(self.test["experiment_id"].astype(str).unique()),
        }


def assert_no_experiment_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_col: str = "experiment_id",
) -> None:
    """Assert that zero experiment IDs overlap across train, validation, and test."""
    train_ids = set(train_df[group_col].astype(str).unique())
    val_ids = set(val_df[group_col].astype(str).unique())
    test_ids = set(test_df[group_col].astype(str).unique())

    if train_ids & val_ids:
        raise AssertionError(f"Data leakage between train and val: {train_ids & val_ids}")
    if train_ids & test_ids:
        raise AssertionError(f"Data leakage between train and test: {train_ids & test_ids}")
    if val_ids & test_ids:
        raise AssertionError(f"Data leakage between val and test: {val_ids & test_ids}")


def grouped_train_val_test_split(
    df: pd.DataFrame,
    group_col: str = "experiment_id",
    stratify_col: str = "drainage_condition",
    train_ratio: float = 0.65,
    val_ratio: float = 0.15,
    test_ratio: float = 0.20,
    random_state: int = 42,
) -> DatasetSplits:
    """Split DataFrame into train, validation, and test sets grouped by `experiment_id`.

    Balances splits across primary experiment scenarios (when `stratify_col` is
    present) while guaranteeing zero `experiment_id` overlap across splits.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0.")

    unique_groups = df[group_col].astype(str).unique().tolist()
    if len(unique_groups) < 3:
        raise ValueError(
            f"At least 3 distinct '{group_col}' runs are required for train/val/test "
            f"grouped splitting, found {len(unique_groups)}."
        )

    rng = np.random.default_rng(random_state)
    train_ids: List[str] = []
    val_ids: List[str] = []
    test_ids: List[str] = []

    if stratify_col in df.columns:
        # Assign each experiment a single primary scenario for balanced group allocation
        group_labels: Dict[str, str] = {}
        for exp_id, grp in df.groupby(group_col, sort=False):
            counts = grp[stratify_col].astype(str).value_counts()
            # Prefer non-NORMAL dominant scenario if present (e.g., blockage run with brief normal ramp)
            non_normal = [lbl for lbl in counts.index if lbl != "NORMAL"]
            if non_normal and counts[non_normal[0]] >= 0.25 * len(grp):
                group_labels[str(exp_id)] = non_normal[0]
            else:
                group_labels[str(exp_id)] = str(counts.index[0])

        buckets: Dict[str, List[str]] = {}
        for exp_id, label in group_labels.items():
            buckets.setdefault(label, []).append(exp_id)

        for label in sorted(buckets.keys()):
            exp_list = list(buckets[label])
            rng.shuffle(exp_list)
            n = len(exp_list)
            if n >= 3:
                n_val = max(1, int(round(n * val_ratio)))
                n_test = max(1, int(round(n * test_ratio)))
                while n - (n_val + n_test) < 1:
                    if n_test > 1:
                        n_test -= 1
                    elif n_val > 1:
                        n_val -= 1
                    else:
                        break
                n_train = n - n_val - n_test
                train_ids.extend(exp_list[:n_train])
                val_ids.extend(exp_list[n_train : n_train + n_val])
                test_ids.extend(exp_list[n_train + n_val :])
            elif n == 2:
                train_ids.append(exp_list[0])
                test_ids.append(exp_list[1])
            else:
                train_ids.append(exp_list[0])
    else:
        shuffled = list(unique_groups)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_val = max(1, int(round(n * val_ratio)))
        n_test = max(1, int(round(n * test_ratio)))
        n_train = n - n_val - n_test
        train_ids = shuffled[:n_train]
        val_ids = shuffled[n_train : n_train + n_val]
        test_ids = shuffled[n_train + n_val :]

    # Ensure every split has at least 1 experiment if stratification left val or test empty
    all_assigned = train_ids + val_ids + test_ids
    if not val_ids and len(train_ids) > 1:
        val_ids.append(train_ids.pop())
    if not test_ids and len(train_ids) > 1:
        test_ids.append(train_ids.pop())
    if not train_ids or not val_ids or not test_ids:
        raise ValueError(
            f"Unable to populate all three splits from {len(all_assigned)} experiments."
        )

    train_df = df[df[group_col].astype(str).isin(train_ids)].reset_index(drop=True)
    val_df = df[df[group_col].astype(str).isin(val_ids)].reset_index(drop=True)
    test_df = df[df[group_col].astype(str).isin(test_ids)].reset_index(drop=True)

    assert_no_experiment_leakage(train_df, val_df, test_df, group_col=group_col)
    return DatasetSplits(train=train_df, val=val_df, test=test_df)


def prepare_training_splits(
    source: str | None = None,
    csv_path: Path | None = None,
    cfg: Settings = settings,
    random_state: int = 42,
) -> Tuple[DatasetSplits, Dict[str, object], PreprocessingReport]:
    """Load dataset (synthetic OR experimental), preprocess causally, and split by experiment_id."""
    raw_df, provenance = load_dataset(source=source, csv_path=csv_path, cfg=cfg, require_targets=True)
    featured_df, prep_report = preprocess_dataset(raw_df, cfg=cfg, drop_out_of_range=True)
    splits = grouped_train_val_test_split(featured_df, random_state=random_state)
    return splits, provenance, prep_report


def save_model_bundle(bundle: Dict[str, object], output_path: Path) -> Path:
    """Persist a model bundle dictionary with Joblib."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path)
    return output_path
