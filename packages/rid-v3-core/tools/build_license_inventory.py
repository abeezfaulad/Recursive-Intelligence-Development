from __future__ import annotations
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
files=sorted(p.relative_to(ROOT).as_posix() for p in (ROOT/"src"/"rid_v3").glob("*.py"))
report={"distribution":"rid-v3-core","version":"0.1.0","declared_license":"Apache-2.0","license_file":"LICENSE","runtime_dependencies":[],"vendored_third_party_code":[],"package_source_files":files,"scope_note":"Static package inventory; not a legal opinion or a substitute for contributor/provenance review."}
(ROOT/"license-inventory.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\\n",encoding="utf-8")
print(f"license inventory written for {len(files)} package modules")
