from __future__ import annotations
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[1]
MANIFEST = json.loads((ROOT / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))

def main() -> None:
    errors = []
    for item in MANIFEST["files"]:
        source = REPOSITORY / item["source"]
        target = REPOSITORY / item["destination"]
        if not source.is_file() or not target.is_file():
            errors.append(f"missing source or package file: {source} / {target}")
            continue
        raw = source.read_bytes()
        digest = hashlib.sha256(b"blob " + str(len(raw)).encode("ascii") + b"\\0" + raw).hexdigest()
        if digest != item["source_git_blob_sha256"]:
            errors.append(f"prototype source changed since manifest freeze: {item['source']}")
            continue
        expected = raw.decode("utf-8").replace("prototypes.rid_v3", "rid_v3")
        actual = target.read_text(encoding="utf-8")
        if actual != expected:
            errors.append(f"packaged source differs after the one permitted namespace rewrite: {item['destination']}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"source parity passed: {len(MANIFEST['files'])} frozen modules")

if __name__ == "__main__":
    main()
