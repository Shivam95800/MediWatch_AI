"""Reproducible, leakage-free patient-level stratified train/val/test splitting."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit


def assert_disjoint_splits(splits: dict[str, list[Any]]) -> None:
    """Raise ValueError if any patient/stay ID appears in more than one split."""
    train = set(splits["train"])
    val = set(splits["val"])
    test = set(splits["test"])
    if train & val or train & test or val & test:
        raise ValueError("Data leakage detected: overlapping IDs between train/val/test splits!")


def create_patient_splits(
    record_ids: Sequence[int | str],
    labels: Sequence[int],
    *,
    group_ids: Sequence[str | int] | None = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[int | str]]:
    """Split records into disjoint train/val/test sets preserving class balance.

    When `group_ids` is supplied (e.g., eICU `uniquepid`), all stays belonging
    to the same person stay strictly in the same split.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    ids_arr = np.asarray(record_ids, dtype=object)
    y_arr = np.asarray(labels, dtype=int)
    if len(ids_arr) != len(y_arr):
        raise ValueError("record_ids and labels must have the same length.")
    if len(ids_arr) < 10:
        raise ValueError("Need at least 10 records to construct stratified splits.")

    if group_ids is None:
        # Step 1: hold out train vs (val + test)
        sss1 = StratifiedShuffleSplit(n_splits=1, train_size=train_ratio, random_state=seed)
        train_idx, temp_idx = next(sss1.split(ids_arr, y_arr))

        # Step 2: divide remaining temp_idx proportionally into val and test
        relative_val = val_ratio / (val_ratio + test_ratio)
        sss2 = StratifiedShuffleSplit(n_splits=1, train_size=relative_val, random_state=seed + 1)
        val_rel, test_rel = next(sss2.split(ids_arr[temp_idx], y_arr[temp_idx]))
        val_idx = temp_idx[val_rel]
        test_idx = temp_idx[test_rel]
    else:
        groups_arr = np.asarray(group_ids, dtype=object)
        # Assign via StratifiedGroupKFold into 20 buckets for approximate 70/15/15 split.
        df = pd.DataFrame({"idx": np.arange(len(ids_arr)), "y": y_arr, "g": groups_arr})
        sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
        train_parts, val_parts, test_parts = [], [], []
        n_train_folds = max(1, round(train_ratio * 20))
        n_val_folds = max(1, round(val_ratio * 20))
        for fold_idx, (_tr, hold) in enumerate(sgkf.split(df["idx"], df["y"], df["g"])):
            if fold_idx < n_train_folds:
                train_parts.append(hold)
            elif fold_idx < n_train_folds + n_val_folds:
                val_parts.append(hold)
            else:
                test_parts.append(hold)
        train_idx = np.concatenate(train_parts)
        val_idx = np.concatenate(val_parts)
        test_idx = np.concatenate(test_parts)

    splits: dict[str, list[int | str]] = {
        "train": sorted(ids_arr[train_idx].tolist()),
        "val": sorted(ids_arr[val_idx].tolist()),
        "test": sorted(ids_arr[test_idx].tolist()),
    }
    assert_disjoint_splits(splits)
    return splits


def save_splits(
    splits: dict[str, list[int | str]],
    output_path: Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Persist canonical split manifest to JSON (reused by ML and DL phases)."""
    assert_disjoint_splits(splits)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata or {},
        "counts": {name: len(ids) for name, ids in splits.items()},
        "splits": splits,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_splits(path: Path) -> dict[str, list[int | str]]:
    """Load and sanity-check a persisted canonical split manifest."""
    data = json.loads(path.read_text(encoding="utf-8"))
    splits = data["splits"]
    assert_disjoint_splits(splits)
    return splits
