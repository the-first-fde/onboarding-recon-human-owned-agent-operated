"""E8-20: 명시적으로 실행하는 Notion 읽기 전용 스냅샷 명령."""
from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recon.access import KnowledgePolicyError
from recon.notion import fetch_pages, load_allowlist
from recon.notion_normalize import NotionFetch, NotionReadError, to_knowledge_text, write_snapshot


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Read allowlisted Notion documents into a local snapshot")
    parser.add_argument("--allowlist", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        allow = load_allowlist(args.allowlist)
        raw = asyncio.run(fetch_pages(allow))
        observed_at = datetime.now(ZoneInfo("Asia/Seoul"))
        texts = {entry.doc_id: to_knowledge_text(NotionFetch.from_response(raw[entry.doc_id], entry.doc_id), entry) for entry in allow.entries}
        write_snapshot(texts, args.out, observed_at)
    except NotionReadError as error:
        print(str(error), file=sys.stderr)
        return 1
    except KnowledgePolicyError as error:
        print(error.code, file=sys.stderr)
        return 1
    except Exception:
        print("notion: unexpected_error", file=sys.stderr)
        return 1
    print(f"documents: {len(texts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
