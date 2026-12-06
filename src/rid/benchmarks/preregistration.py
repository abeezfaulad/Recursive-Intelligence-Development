"""Freeze and verify experiment preregistration artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
_REVISION = re.compile(r"^[0-9a-f]{40,64}$", re.IGNORECASE)
_PLACEHOLDERS = re.compile(r"\[TO COMPLETE\]|\bTODO\b|\bTBD\b|<\s*fill\b", re.IGNORECASE)
_REQUIRED_SECTIONS = (
    "## 1. Research question and hypothesis",
    "## 2. Data provenance and eligibility",
    "## 3. Split and episode design",
    "## 4. Frozen methods and compute budget",
    "## 5. Outcomes and estimands",
    "## 6. Statistical analysis plan",
    "## 7. Stopping, exclusions, and reporting",
    "## 8. Sign-off",
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def freeze_preregistration(
    protocol_path: str | Path,
    manifest_path: str | Path,
    *,
    code_revision: str,
    final_test_unopened: bool,
) -> dict:
    """Create a write-once manifest for a completed preregistration.

    The final-test flag is an author attestation, not technical proof that
    labels or metrics were never inspected.
    """
    source = Path(protocol_path)
    target = Path(manifest_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    if not _REVISION.fullmatch(code_revision):
        raise ValueError("code_revision must be a full 40- or 64-character Git SHA")
    if final_test_unopened is not True:
        raise ValueError("the author must attest that final-test results remain unopened")
    raw = source.read_bytes()
    if len(raw.strip()) < 200:
        raise ValueError("preregistration is too short to freeze")
    text = raw.decode("utf-8")
    placeholder = _PLACEHOLDERS.search(text)
    if placeholder:
        raise ValueError(f"unfilled preregistration placeholder: {placeholder.group(0)}")
    missing_sections = [heading for heading in _REQUIRED_SECTIONS if heading not in text]
    if missing_sections:
        raise ValueError(f"preregistration is missing required sections: {missing_sections}")
    section_bodies = []
    for index, heading in enumerate(_REQUIRED_SECTIONS):
        start = text.index(heading) + len(heading)
        next_heading = (
            text.index(_REQUIRED_SECTIONS[index + 1], start)
            if index + 1 < len(_REQUIRED_SECTIONS)
            else len(text)
        )
        section_bodies.append((heading, text[start:next_heading].strip()))
    incomplete_sections = [heading for heading, body in section_bodies if len(body) < 20]
    if incomplete_sections:
        raise ValueError(f"preregistration sections are empty or too short: {incomplete_sections}")
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "protocol_file": source.name,
        "protocol_sha256": hashlib.sha256(raw).hexdigest(),
        "code_revision": code_revision.lower(),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "final_test_unopened_author_attestation": True,
        "attestation_limit": (
            "This is an author declaration; the manifest cannot prove that "
            "final-test information was not previously accessed."
        ),
    }
    # Exclusive creation prevents silently replacing an existing freeze.
    with target.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return manifest


def verify_preregistration(
    protocol_path: str | Path,
    manifest_path: str | Path,
    *,
    expected_revision: str | None = None,
) -> dict:
    source, manifest_file = Path(protocol_path), Path(manifest_path)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported preregistration manifest schema")
    if manifest.get("protocol_file") != source.name:
        raise ValueError("protocol filename does not match frozen manifest")
    actual_hash = sha256_file(source)
    if actual_hash != manifest.get("protocol_sha256"):
        raise ValueError("preregistration protocol hash mismatch")
    revision = manifest.get("code_revision", "")
    if not _REVISION.fullmatch(revision):
        raise ValueError("manifest contains an invalid code revision")
    if expected_revision is not None and revision.lower() != expected_revision.lower():
        raise ValueError("code revision does not match requested revision")
    if manifest.get("final_test_unopened_author_attestation") is not True:
        raise ValueError("manifest lacks the final-test unopened attestation")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--protocol", required=True)
    freeze.add_argument("--manifest", required=True)
    freeze.add_argument("--code-revision", required=True)
    freeze.add_argument("--confirm-final-test-unopened", action="store_true")
    verify = sub.add_parser("verify")
    verify.add_argument("--protocol", required=True)
    verify.add_argument("--manifest", required=True)
    verify.add_argument("--expected-revision")
    args = parser.parse_args()
    if args.command == "freeze":
        result = freeze_preregistration(
            args.protocol, args.manifest, code_revision=args.code_revision,
            final_test_unopened=args.confirm_final_test_unopened,
        )
    else:
        result = verify_preregistration(
            args.protocol, args.manifest, expected_revision=args.expected_revision,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
