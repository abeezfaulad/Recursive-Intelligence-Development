"""Create a CycloneDX SBOM bound to the exact wheel and sdist bytes."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import zipfile

dist = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
artifacts = sorted([*dist.glob("*.whl"), *dist.glob("*.tar.gz")])
if len(artifacts) != 2:
    raise SystemExit("expected exactly one wheel and one sdist")

components = [{
    "type": "library",
    "name": "rid-v3-core",
    "version": "0.1.0",
    "purl": "pkg:pypi/rid-v3-core@0.1.0",
    "scope": "required",
    "description": "Research-stage CPU tensor and first-order autodiff prototype; no runtime dependencies.",
}]
for path in artifacts:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    components.append({
        "type": "file",
        "name": path.name,
        "hashes": [{"alg": "SHA-256", "content": digest}],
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
bom = {
    "bomFormat": "CycloneDX",
    "specVersion": "1.5",
    "version": 1,
    "metadata": {
        "component": components[0],
        "properties": [
            {"name": "rid:runtime-dependencies", "value": "none"},
            {"name": "rid:build-dependencies", "value": "setuptools==75.8.0"},
            {"name": "rid:scope", "value": "research prototype; not a complete runtime"},
        ],
    },
    "components": components[1:],
    "dependencies": [{"ref": "pkg:pypi/rid-v3-core@0.1.0", "dependsOn": []}],
}
(dist / "rid-v3-core.cdx.json").write_text(json.dumps(bom, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(f"Wrote SBOM for {[p.name for p in artifacts]}")
