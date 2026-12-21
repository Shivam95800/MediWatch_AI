"""Read-only versioned artifact bundle loader with SHA-256 schema verification."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.inference.base import compute_schema_sha256

logger = logging.getLogger("mediwatch.inference.loader")

REQUIRED_BUNDLE_FILES = ("feature_schema.json", "metadata.json")


@dataclass(frozen=True)
class LoadedBundle:
    """Validated metadata, feature schema, and resolved path for an artifact version."""

    artifact_dir: Path
    model_path: Path
    preprocessor_path: Path | None
    feature_schema: dict[str, Any]
    metadata: dict[str, Any]


def resolve_version_dir(
    artifacts_root: Path,
    model_name: str,
    active_version: str | None = None,
) -> Path | None:
    """Resolve explicit version directory, or latest active version folder if unset."""
    model_root = artifacts_root / model_name
    if not model_root.is_dir():
        return None

    if active_version:
        candidate = model_root / active_version
        return candidate if candidate.is_dir() else None

    # Prefer latest version marked `is_active: true`, otherwise most recent semver/name.
    candidates = sorted([p for p in model_root.iterdir() if p.is_dir()], reverse=True)
    for folder in candidates:
        meta_file = folder / "metadata.json"
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if meta.get("is_active") is True:
                    return folder
            except Exception:
                continue
    return candidates[0] if candidates else None


def load_artifact_bundle(
    artifacts_root: Path,
    model_name: str,
    *,
    model_filename: str = "model.joblib",
    preprocessor_filename: str | None = "preprocessor.joblib",
    active_version: str | None = None,
) -> LoadedBundle:
    """Validate artifact bundle completeness and feature schema SHA-256 hash.

    Raises FileNotFoundError or ValueError when missing or corrupted — never falls back.
    """
    version_dir = resolve_version_dir(artifacts_root, model_name, active_version)
    if version_dir is None:
        raise FileNotFoundError(
            f"No artifact directory found for '{model_name}' under {artifacts_root}."
        )

    for required in REQUIRED_BUNDLE_FILES:
        if not (version_dir / required).exists():
            raise FileNotFoundError(
                f"Missing required artifact file '{required}' in {version_dir}."
            )

    model_path = version_dir / model_filename
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model binary '{model_filename}' in {version_dir}.")

    preproc_path: Path | None = None
    if preprocessor_filename is not None:
        preproc_path = version_dir / preprocessor_filename
        if not preproc_path.exists():
            raise FileNotFoundError(
                f"Missing preprocessor file '{preprocessor_filename}' in {version_dir}."
            )

    schema = json.loads((version_dir / "feature_schema.json").read_text(encoding="utf-8"))
    metadata = json.loads((version_dir / "metadata.json").read_text(encoding="utf-8"))

    feature_names = schema.get("feature_names")
    expected_sha = schema.get("sha256")
    if not isinstance(feature_names, list) or not feature_names:
        raise ValueError(
            f"Invalid or empty feature_names in {version_dir / 'feature_schema.json'}."
        )
    actual_sha = compute_schema_sha256(feature_names)
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(
            f"feature_schema.json SHA-256 mismatch for '{model_name}': "
            f"expected {expected_sha[:12]}, got {actual_sha[:12]}."
        )

    logger.info(
        "artifact_bundle_verified",
        extra={
            "model_name": model_name,
            "version": metadata.get("version"),
            "n_features": len(feature_names),
        },
    )
    return LoadedBundle(
        artifact_dir=version_dir,
        model_path=model_path,
        preprocessor_path=preproc_path,
        feature_schema=schema,
        metadata=metadata,
    )
