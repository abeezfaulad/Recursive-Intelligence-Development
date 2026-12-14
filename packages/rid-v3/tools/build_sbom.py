"""Create a CycloneDX SBOM bound to exact wheel/sdist bytes and build tools."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
dist = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
artifacts = sorted([*dist.glob("*.whl"), *dist.glob("*.tar.gz")])
if len(artifacts) != 2:
    raise SystemExit("expected exactly one wheel and one sdist")
freeze = ROOT / "build-dependencies.txt"
if not freeze.is_file():
    raise SystemExit("missing frozen build-dependencies.txt evidence")

build_dependencies = []
for line in freeze.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line or line.startswith("#") or "==" not in line:
        continue
    name, version = line.split("==", 1)
    normalized = re.sub(r"[-_.]+", "-", name).lower()
    build_dependencies.append((normalized, version))

components = [{
    "type": "library",
    "name": "rid-v3-core",
    "version": "0.1.0",
    "purl": "pkg:pypi/rid-v3-core@0.1.0",
    "scope": "required",
    "description": "Research-stage CPU tensor and first-order autodiff prototype; no runtime dependencies.",
}]
for path in artifacts:
    components.append({
        "type": "file",
        "name": path.name,
        "hashes": [{"alg": "SHA-256", "content": hashlib.sha256(path.read_bytes()).hexdigest()}],
        "properties": [{"name": "rid:artifact-role", "value": "built-distribution"}],
    })
wheel = next(p for p in artifacts if p.suffix == ".whl")
with zipfile.ZipFile(wheel) as archive:
    package_files = sorted(n for n in archive.namelist() if n.startswith("rid_v3/"))
    for name in package_files:
        components.append({
            "type": "file",
            "name": name,
            "hashes": [{"alg": "SHA-256", "content": hashlib.sha256(archive.read(name)).hexdigest()}],
            "properties": [{"name": "rid:artifact-member", "value": wheel.name}],
        })
for name, version in build_dependencies:
    components.append({
        "type": "library",
        "name": name,
        "version": version,
        "purl": f"pkg:pypi/{name}@{version}",
        "scope": "excluded",
        "properties": [{"name": "rid:dependency-scope", "value": "build-environment-only"}],
    })

bom = {
    "bomFormat": "CycloneDX",
    "specVersion": "1.5",
    "version": 1,
    "metadata": {
        "component": components[0],
        "properties": [
            {"name": "rid:runtime-dependencies", "value": "none"},
            {"name": "rid:optional-dependencies", "value": "none"},
            {"name": "rid:build-dependencies", "value": ";".join(f"{n}=={v}" for n, v in build_dependencies)},
            {"name": "rid:scope", "value": "research prototype; not a complete runtime"},
        ],
    },
    "components": components[1:],
    "dependencies": [{"ref": "pkg:pypi/rid-v3-core@0.1.0", "dependsOn": []}],
}
(dist / "rid-v3-core.cdx.json").write_text(
    json.dumps(bom, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(f"Wrote SBOM for {[p.name for p in artifacts]} with {len(build_dependencies)} build-environment components")
