"""Create and verify immutable run-provenance manifests.

This records inputs and environment metadata for reproducibility. It does not
execute an experiment, archive private data, or guarantee bitwise-identical
results across hardware and nondeterministic libraries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Sequence

SCHEMA_VERSION = 1
_REVISION = re.compile(r"^[0-9a-f]{40,64}$", re.IGNORECASE)
_PACKAGES = ("numpy", "torch", "torch-geometric", "ogb", "scikit-learn")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_versions() -> dict[str, str | None]:
    result = {}
    for package in _PACKAGES:
        try:
            result[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            result[package] = None
    return result


def create_run_manifest(
    output_path: str | Path,
    *,
    config_path: str | Path,
    data_paths: Sequence[str | Path],
    code_revision: str,
    seed: int,
    command: str,
) -> dict:
    """Write a write-once manifest for a completed or about-to-run experiment."""
    output = Path(output_path)
    config = Path(config_path)
    if not config.is_file():
        raise FileNotFoundError(config)
    if not _REVISION.fullmatch(code_revision):
        raise ValueError("code_revision must be a full 40- or 64-character Git SHA")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if not isinstance(command, str) or not command.strip():
        raise ValueError("command must be a non-empty string")
    datasets = []
    seen_names = set()
    for raw_path in data_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.name in seen_names:
            raise ValueError("data files must have unique basenames in the manifest")
        seen_names.add(path.name)
        datasets.append({
            "file": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    if not datasets:
        raise ValueError("at least one data file is required")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_revision": code_revision.lower(),
        "seed": seed,
        "command": command.strip(),
        "config": {"file": config.name, "size_bytes": config.stat().st_size,
                   "sha256": sha256_file(config)},
        "data": datasets,
        "environment": {
            "python": sys.version,
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "packages": _package_versions(),
        },
        "limitations": [
            "This is a provenance manifest, not an experiment runner.",
            "It records package versions and file hashes, not all system libraries or hardware state.",
            "Nondeterministic kernels and hardware differences can prevent bitwise reproduction.",
            "The manifest does not contain or copy dataset contents.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return manifest


def verify_run_manifest(
    manifest_path: str | Path,
    *,
    config_path: str | Path,
    data_paths: Sequence[str | Path],
    expected_revision: str | None = None,
) -> dict:
    """Verify recorded source/config/data hashes and optional Git revision."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported run manifest schema")
    revision = manifest.get("code_revision", "")
    if not _REVISION.fullmatch(revision):
        raise ValueError("manifest contains an invalid code revision")
    if expected_revision is not None and revision.lower() != expected_revision.lower():
        raise ValueError("code revision does not match requested revision")
    config = Path(config_path)
    if not config.is_file():
        raise FileNotFoundError(config)
    recorded_config = manifest.get("config", {})
    if recorded_config.get("file") != config.name or recorded_config.get("sha256") != sha256_file(config):
        raise ValueError("configuration file does not match run manifest")
    expected_data = {item.get("file"): item for item in manifest.get("data", [])}
    supplied = {}
    for raw_path in data_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.name in supplied:
            raise ValueError("data files must have unique basenames")
        supplied[path.name] = path
    if set(supplied) != set(expected_data):
        raise ValueError("supplied data files do not match run manifest")
    for name, path in supplied.items():
        record = expected_data[name]
        if record.get("size_bytes") != path.stat().st_size or record.get("sha256") != sha256_file(path):
            raise ValueError(f"data file does not match run manifest: {name}")
    return {
        "verified": True,
        "code_revision": revision,
        "seed": manifest.get("seed"),
        "config": config.name,
        "data_files": sorted(supplied),
        "environment_recorded": bool(manifest.get("environment")),
        "note": "Input provenance verified; execution reproducibility is not guaranteed.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    capture = sub.add_parser("capture")
    capture.add_argument("--output", required=True)
    capture.add_argument("--config", required=True)
    capture.add_argument("--data", nargs="+", required=True)
    capture.add_argument("--code-revision", required=True)
    capture.add_argument("--seed", type=int, required=True)
    capture.add_argument("--command", required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--manifest", required=True)
    verify.add_argument("--config", required=True)
    verify.add_argument("--data", nargs="+", required=True)
    verify.add_argument("--expected-revision")
    args = parser.parse_args()
    if args.action == "capture":
        result = create_run_manifest(
            args.output, config_path=args.config, data_paths=args.data,
            code_revision=args.code_revision, seed=args.seed, command=args.command,
        )
    else:
        result = verify_run_manifest(
            args.manifest, config_path=args.config, data_paths=args.data,
            expected_revision=args.expected_revision,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
