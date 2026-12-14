"""Recompute every SBOM artifact/member hash and validate dependency scopes."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
dist = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
bom = json.loads((dist / "rid-v3-core.cdx.json").read_text(encoding="utf-8"))
components = bom["components"]
artifact_components = {
    c["name"]: c for c in components
    if any(p["name"] == "rid:artifact-role" and p["value"] == "built-distribution" for p in c.get("properties", []))
}
artifacts = sorted([*dist.glob("*.whl"), *dist.glob("*.tar.gz")])
if set(artifact_components) != {p.name for p in artifacts}:
    raise SystemExit("SBOM artifact list does not match files in dist/")
for path in artifacts:
    expected = artifact_components[path.name]["hashes"][0]["content"]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected != actual:
        raise SystemExit(f"SBOM artifact hash mismatch: {path.name}")

wheel = next(p for p in artifacts if p.suffix == ".whl")
member_components = {
    c["name"]: c for c in components
    if any(p["name"] == "rid:artifact-member" and p["value"] == wheel.name for p in c.get("properties", []))
}
with zipfile.ZipFile(wheel) as archive:
    members = {n for n in archive.namelist() if n.startswith("rid_v3/")}
    if set(member_components) != members:
        raise SystemExit("SBOM wheel-member inventory does not match the wheel")
    for name in members:
        actual = hashlib.sha256(archive.read(name)).hexdigest()
        if member_components[name]["hashes"][0]["content"] != actual:
            raise SystemExit(f"SBOM member hash mismatch: {name}")

build_lines = set()
for line in (ROOT / "build-dependencies.txt").read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if line and "==" in line:
        name, version = line.split("==", 1)
        normalized = re.sub(r"[-_.]+", "-", name).lower()
        build_lines.add(f"{normalized}=={version}")
build_components = {
    f'{c["name"]}=={c["version"]}' for c in components
    if c.get("scope") == "excluded"
    and any(p["name"] == "rid:dependency-scope" and p["value"] == "build-environment-only" for p in c.get("properties", []))
}
if build_components != build_lines:
    raise SystemExit(f"SBOM build-environment inventory mismatch: missing={sorted(build_lines - build_components)}, extra={sorted(build_components - build_lines)}")
root = bom["metadata"]["component"]
if root["purl"] != "pkg:pypi/rid-v3-core@0.1.0":
    raise SystemExit("unexpected SBOM root component")
if bom["dependencies"] != [{"ref": root["purl"], "dependsOn": []}]:
    raise SystemExit("SBOM runtime dependency graph must remain empty")
print("CycloneDX SBOM verified against exact wheel, sdist, wheel members, and frozen build environment.")
