from __future__ import annotations
import hashlib
import json
import sys
import zipfile
from pathlib import Path

dist=Path(sys.argv[1] if len(sys.argv)>1 else "dist")
bom=json.loads((dist/"rid-v3-core.cdx.json").read_text(encoding="utf-8"))
components=bom["components"]
artifacts=sorted([*dist.glob("*.whl"),*dist.glob("*.tar.gz")])
artifact_map={c["name"]:c for c in components if any(p.get("name")=="rid:artifact-role" for p in c.get("properties",[]))}
if set(artifact_map)!={p.name for p in artifacts}: raise SystemExit("SBOM artifact inventory mismatch")
for path in artifacts:
    if artifact_map[path.name]["hashes"][0]["content"]!=hashlib.sha256(path.read_bytes()).hexdigest(): raise SystemExit(f"artifact hash mismatch: {path.name}")
wheel=next(p for p in artifacts if p.suffix==".whl")
member_map={c["name"]:c for c in components if any(p.get("name")=="rid:artifact-member" and p.get("value")==wheel.name for p in c.get("properties",[]))}
with zipfile.ZipFile(wheel) as archive:
    names={n for n in archive.namelist() if n.startswith("rid_v3/")}
    if set(member_map)!=names: raise SystemExit("SBOM wheel-member inventory mismatch")
    for name in names:
        if member_map[name]["hashes"][0]["content"]!=hashlib.sha256(archive.read(name)).hexdigest(): raise SystemExit(f"wheel member hash mismatch: {name}")
root = bom.get("metadata", {}).get("component", {})
root_ref = "pkg:pypi/rid-v3-core@0.1.0"
if root.get("bom-ref") != root_ref or root.get("purl") != root_ref: raise SystemExit("CycloneDX root component reference is missing or inconsistent")
if bom.get("dependencies") != [{"ref":root_ref,"dependsOn":[]}]: raise SystemExit("unexpected runtime dependency graph")
print("CycloneDX SBOM hashes and empty runtime dependency graph verified")
