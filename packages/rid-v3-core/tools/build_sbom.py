from __future__ import annotations
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
dist = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
artifacts = sorted([*dist.glob("*.whl"), *dist.glob("*.tar.gz")])
if len(artifacts) != 2:
    raise SystemExit("expected one wheel and one sdist")
freeze = ROOT / "build-dependencies.txt"
if not freeze.is_file():
    raise SystemExit("missing pip freeze evidence")
components = []
for path in artifacts:
    components.append({"type":"file","name":path.name,"hashes":[{"alg":"SHA-256","content":hashlib.sha256(path.read_bytes()).hexdigest()}],"properties":[{"name":"rid:artifact-role","value":"built-distribution"}]})
wheel = next(path for path in artifacts if path.suffix == ".whl")
with zipfile.ZipFile(wheel) as archive:
    for name in sorted(n for n in archive.namelist() if n.startswith("rid_v3/")):
        components.append({"type":"file","name":name,"hashes":[{"alg":"SHA-256","content":hashlib.sha256(archive.read(name)).hexdigest()}],"properties":[{"name":"rid:artifact-member","value":wheel.name}]})
for line in freeze.read_text(encoding="utf-8").splitlines():
    if "==" in line and not line.startswith("#"):
        name, version = line.split("==", 1)
        components.append({"type":"library","name":name.lower().replace("_","-"),"version":version,"scope":"excluded","properties":[{"name":"rid:dependency-scope","value":"build-environment-only"}]})
bom={"bomFormat":"CycloneDX","specVersion":"1.5","version":1,"metadata":{"component":{"type":"library","name":"rid-v3-core","version":"0.1.0","purl":"pkg:pypi/rid-v3-core@0.1.0","bom-ref":"pkg:pypi/rid-v3-core@0.1.0"},"properties":[{"name":"rid:runtime-dependencies","value":"none"},{"name":"rid:optional-dependencies","value":"none"}]},"components":components,"dependencies":[{"ref":"pkg:pypi/rid-v3-core@0.1.0","dependsOn":[]}]}
(dist / "rid-v3-core.cdx.json").write_text(json.dumps(bom,indent=2,sort_keys=True)+"\n",encoding="utf-8")
print(f"wrote CycloneDX SBOM for {len(artifacts)} distributions and {len(components)} components")
