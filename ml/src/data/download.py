"""Download and SHA-256 verify open-access PhysioNet datasets for MediWatch AI.

Datasets configured (both Open Access, no credentialed DUA required):
- PhysioNet/CinC Challenge 2012 (Set A) — ODC-By v1.0
- eICU Collaborative Research Database Demo — ODbL v1.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import tarfile
from pathlib import Path
from typing import Any

import requests
import yaml

logger = logging.getLogger("mediwatch.ml.download")


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(manifest_path: Path) -> dict[str, str]:
    if not manifest_path.exists():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _save_manifest(manifest_path: Path, manifest: dict[str, str]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def _download_file(url: str, destination: Path, timeout: int = 60) -> None:
    """Stream-download a file atomically via a `.part` temporary file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    logger.info("Downloading %s -> %s", url, destination)
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    handle.write(chunk)
    tmp_path.replace(destination)


def _extract_tar_safely(archive_path: Path, target_dir: Path) -> None:
    """Extract tar.gz preventing path-traversal (`..`) entries."""
    with tarfile.open(archive_path, "r:gz") as tar:
        base = target_dir.resolve()
        for member in tar.getmembers():
            member_path = (target_dir / member.name).resolve()
            if not str(member_path).startswith(str(base)):
                raise ValueError(f"Unsafe archive entry detected: {member.name}")
        tar.extractall(path=target_dir)


def download_dataset(
    name: str,
    cfg: dict[str, Any],
    raw_dir: Path,
    *,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, str]:
    """Download all files for a configured open-access dataset."""
    target_dir = raw_dir / name
    base_url = cfg["base_url"].rstrip("/")
    recorded: dict[str, str] = {}

    for filename in cfg["files"]:
        url = f"{base_url}/{filename}"
        dest = target_dir / filename
        rel_key = f"{name}/{filename}"
        if dry_run:
            logger.info("[DRY RUN] Would download %s -> %s", url, dest)
            continue
        if dest.exists() and not overwrite:
            logger.info("Skipping existing file: %s", dest)
        else:
            _download_file(url, dest)
        recorded[rel_key] = sha256_file(dest)

        if filename.endswith(".tar.gz"):
            extracted_marker = target_dir / filename.removesuffix(".tar.gz")
            if not extracted_marker.exists() or overwrite:
                logger.info("Extracting %s -> %s", dest, target_dir)
                _extract_tar_safely(dest, target_dir)

    return recorded


def verify_checksums(raw_dir: Path) -> list[str]:
    """Verify every recorded file in `checksums.json` matches its SHA-256 hash."""
    manifest_path = raw_dir / "checksums.json"
    manifest = _load_manifest(manifest_path)
    if not manifest:
        raise FileNotFoundError(f"No checksum manifest found at {manifest_path}")

    failures: list[str] = []
    for rel_path, expected in manifest.items():
        full_path = raw_dir / rel_path
        if not full_path.exists():
            failures.append(f"MISSING: {rel_path}")
            continue
        actual = sha256_file(full_path)
        if actual != expected:
            failures.append(f"MISMATCH: {rel_path} (expected {expected[:12]}, got {actual[:12]})")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Download open-access PhysioNet datasets.")
    parser.add_argument("--config", default="ml/configs/data_pipeline.yaml")
    parser.add_argument(
        "--dataset",
        choices=["challenge2012", "eicu_demo", "all"],
        default="all",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    raw_dir = Path(config["paths"]["raw_dir"])

    if args.verify_only:
        failures = verify_checksums(raw_dir)
        if failures:
            for item in failures:
                logger.error(item)
            raise SystemExit(1)
        logger.info("All dataset checksums verified cleanly.")
        return

    manifest_path = raw_dir / "checksums.json"
    manifest = _load_manifest(manifest_path)
    targets = (
        list(config["datasets"].keys()) if args.dataset == "all" else [args.dataset]
    )

    for ds_name in targets:
        new_hashes = download_dataset(
            ds_name,
            config["datasets"][ds_name],
            raw_dir,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
        )
        manifest.update(new_hashes)

    if not args.dry_run:
        _save_manifest(manifest_path, manifest)
        logger.info("Saved checksum manifest to %s", manifest_path)


if __name__ == "__main__":
    main()
