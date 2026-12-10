"""커밋 전 개인정보 · 데이터 파일 검사 (docs/04_security.md S9).

python scripts/pii_scan.py --staged   # pre-commit 훅이 부른다: 스테이징된 파일 · 추가된 줄
python scripts/pii_scan.py --all      # 추적 중인 파일 전체
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys

BLOCKED_PATHS = re.compile(
    r"^(?:data/(?!README\.md$)(?!.*\.gitkeep$)|out/|backups/)"
    r"|(?:^|/)\.env(?:\.(?!example$)[^/]*)?$"
    r"|\.(?:(?:dump|backup)(?:\.sql)?|pgdump|sql\.(?:gz|bz2|xz|zst))(?:/|\Z)"
    r"|(?:^|/)[0-9]+\.dat(?:\.(?:gz|lz4|zst))?(?:/|\Z)"
    r"|(?:^|/)(?:blob_[0-9]+\.dat|blobs_[0-9]+\.toc)(?:/|\Z)"
)
HEADER_BYTES = 8192
SQL_DUMP_HEADER = re.compile(
    r"\A(?:--[ \t]*\r?\n)?-- PostgreSQL database (?:cluster )?dump[ \t]*(?:\r?\n|\Z)"
)
PATTERNS = {
    "휴대전화": re.compile(r"(?<!\d)01[016789]-?\d{3,4}-?\d{4}(?!\d)"),
    "주민등록번호": re.compile(r"(?<!\d)\d{6}-[1-4]\d{6}(?!\d)"),
    "이메일": re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}"),
}
EMAIL_ALLOW = re.compile(r"@(example\.(com|org)|anthropic\.com)$")


def git(*args: str) -> str:
    # Windows: 콘솔 인코딩(cp949)이 아니라 UTF-8로 읽고, 한글 경로를 이스케이프하지 않게 한다
    return subprocess.run(["git", "-c", "core.quotepath=false", *args], capture_output=True,
                          encoding="utf-8", errors="replace", check=True).stdout


def git_paths(*args: str) -> list[str]:
    return [p for p in git(*args, "-z").split("\0") if p]


def scan_lines(path: str, lines: list[str]) -> list[str]:
    hits = []
    for n, line in enumerate(lines, 1):
        for name, pat in PATTERNS.items():
            for m in pat.finditer(line):
                if name == "이메일" and EMAIL_ALLOW.search(m.group(0)):
                    continue
                hits.append(f"{path}:{n}: {name} 패턴")
    return hits


def _is_dump(prefix: bytes) -> bool:
    if prefix.startswith(b"PGDMP"):
        return True
    if prefix[:100].split(b"\0", 1)[0] == b"toc.dat" and prefix[257:262] == b"ustar":
        return True
    encoding = "utf-8-sig"
    if prefix.startswith((b"\xff\xfe", b"\xfe\xff")):
        encoding = "utf-16"
    try:
        header = prefix.decode(encoding, errors="ignore")
    except UnicodeError:
        return False
    return bool(SQL_DUMP_HEADER.match(header))


def _staged_prefix(path: str) -> bytes:
    # Read the index blob so a different working-tree copy cannot hide the header.
    args = ["git", "cat-file", "blob", f":{path}"]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        prefix = process.stdout.read(HEADER_BYTES)
        if len(prefix) < HEADER_BYTES and process.wait():
            raise subprocess.CalledProcessError(process.returncode, args)
    return prefix


def staged() -> list[str]:
    problems = []
    for path in git_paths("diff", "--cached", "--name-only", "--diff-filter=ACMRT"):
        if BLOCKED_PATHS.search(path):
            problems.append(f"{path}: 추적되면 안 되는 경로")
            continue
        try:
            prefix = _staged_prefix(path)
        except (OSError, subprocess.CalledProcessError):
            problems.append(f"{path}: 인덱스 파일을 읽을 수 없습니다")
            continue
        if _is_dump(prefix):
            problems.append(f"{path}: PostgreSQL 백업 파일")
            continue
        diff = git("diff", "--cached", "-U0", "--", path)
        added = [l[1:] for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++")]
        problems += scan_lines(path, added)
    return problems


def all_files() -> list[str]:
    problems = []
    root = Path.cwd().resolve()
    for path in git_paths("ls-files"):
        if BLOCKED_PATHS.search(path):
            problems.append(f"{path}: 추적되면 안 되는 경로")
            continue
        try:
            file = Path(path).resolve()
            if not file.is_relative_to(root):
                problems.append(f"{path}: 저장소 밖 파일")
                continue
            with file.open("rb") as f:
                prefix = f.read(HEADER_BYTES)
                if _is_dump(prefix):
                    problems.append(f"{path}: PostgreSQL 백업 파일")
                    continue
                if b"\0" in prefix:
                    continue
                problems += scan_lines(path, (prefix + f.read()).decode("utf-8").splitlines())
        except (UnicodeDecodeError, FileNotFoundError):
            pass
        except OSError:
            problems.append(f"{path}: 파일을 읽을 수 없습니다")
    return problems


def main() -> int:
    # 훅에서 stderr 가 파이프일 때 Windows 기본 인코딩으로 한글 · 기호 출력이 깨지지 않게
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--staged", action="store_true")
    g.add_argument("--all", action="store_true")
    args = ap.parse_args()

    problems = all_files() if args.all else staged()
    if problems:
        print("✋ 커밋을 막았습니다 (docs/04_security.md):", file=sys.stderr)
        for p in problems:
            print("  " + p, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
