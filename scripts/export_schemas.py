"""출력 계약 모델(src/recon/output.py) → JSON Schema (schemas/). 백로그: E0-05.

python scripts/export_schemas.py           # schemas/*.schema.json 다시 쓰기
python scripts/export_schemas.py --check   # 커밋된 스키마가 모델과 같은지만 확인 (테스트가 부른다)

schemas/ 는 생성물이다. 직접 고치지 않는다. 프론트(E7)는 여기서 타입을 만든다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recon.output import Bundle, FreshnessFile, Manifest, RunStatusView, RunSummary, ScoreFile, StatusFile  # noqa: E402

SCHEMAS = {
    "status.schema.json": StatusFile,
    "manifest.schema.json": Manifest,
    "bundle.schema.json": Bundle,
    "score.schema.json": ScoreFile,
    "freshness.schema.json": FreshnessFile,
    "run.schema.json": RunSummary,
    "workflow_run.schema.json": RunStatusView,
}


def render() -> dict[str, str]:
    return {name: json.dumps(model.model_json_schema(by_alias=True), ensure_ascii=False, indent=2,
                             sort_keys=True) + "\n"
            for name, model in SCHEMAS.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    stale = []
    for name, text in render().items():
        path = ROOT / "schemas" / name
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
    if stale:
        print("모델과 다른 스키마: " + ", ".join(stale) + " → python scripts/export_schemas.py", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
