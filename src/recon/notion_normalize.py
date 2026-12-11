"""E8-20: MCP 원문 검증 및 결정론적 로컬 지식 스냅샷."""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import tempfile
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, field_validator

from recon.item_ids import ITEM_ID_EXTRACT, is_item_id
from recon.knowledge import KnowledgeContent, KnowledgeDoc, load_knowledge
from recon.access import KnowledgePolicyError

if TYPE_CHECKING:
    from recon.notion import AllowEntry

DOC_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
OUT_ROOT = Path(__file__).resolve().parents[2] / "out"
PERSON_PROPERTIES = ("담당자",)
USED_PROPERTIES = frozenset({
    "문서 ID", "판", "적용일", "date:적용일:start", "date:적용일:end",
    "date:적용일:is_datetime", "AI 열람", "제목", "url", "userDefined:URL",
})
IGNORED_PROPERTIES = frozenset({"상위 항목", "하위 항목", "인사팀 Project", "업무 분류", "업데이트", "관리"})


class NotionReadError(ValueError):
    """외부 입력이나 본문을 오류 메시지에 포함하지 않는다."""

    def __init__(self, doc_id: str, code: str):
        self.doc_id = doc_id if DOC_ID.fullmatch(doc_id) else "notion"
        self.code = code
        super().__init__(f"{self.doc_id}: {code}")


def validate_properties(properties: dict, doc_id: str) -> None:
    if not isinstance(properties, dict):
        raise ValueError
    if any(properties.get(prop) not in (None, "", [], "[]") for prop in PERSON_PROPERTIES):
        raise NotionReadError(doc_id, "person_property_present")
    if properties.get("관리") is not None and not isinstance(properties["관리"], str):
        raise NotionReadError(doc_id, "unknown_property")
    if properties.keys() - USED_PROPERTIES - IGNORED_PROPERTIES - set(PERSON_PROPERTIES):
        raise NotionReadError(doc_id, "unknown_property")


def _is_junction(path: Path) -> bool:
    if hasattr(path, "is_junction"):
        return path.is_junction()
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return False
    return getattr(metadata, "st_reparse_tag", None) == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)


def checked_path(path: Path) -> Path:
    """out 아래의 실제 경로만 반환하며 파일과 상위 경로의 링크를 거부한다."""
    try:
        candidate = Path(path).absolute()
        base = OUT_ROOT.absolute()
        for original in (candidate, base):
            if any(part.is_symlink() or _is_junction(part) for part in (original, *original.parents)):
                raise ValueError
        resolved = candidate.resolve()
        root = base.resolve()
        if resolved == root or not resolved.is_relative_to(root):
            raise ValueError
        return resolved
    except (OSError, RuntimeError, TypeError, ValueError):
        raise NotionReadError("notion", "invalid_path") from None


def _tag_content(text: str, tag: str) -> str:
    _, opening, remainder = text.partition(f"<{tag}>")
    content, closing, _ = remainder.partition(f"</{tag}>")
    if not opening or not closing:
        raise ValueError
    return content


class NotionProperties(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True)
    doc_id: str = Field(alias="문서 ID", min_length=1)
    version: str = Field(alias="판", min_length=1)
    effective_from: date = Field(alias="적용일")
    title: str = Field(alias="제목", min_length=1)
    access: str = Field(alias="AI 열람", min_length=1)

    @field_validator("effective_from", mode="before")
    @classmethod
    def iso_date(cls, value):
        if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise ValueError("invalid date")
        return date.fromisoformat(value)


class NotionFetch(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    properties: NotionProperties
    content: str
    truncated: StrictBool = False
    unknown_block_count: StrictInt = 0

    @classmethod
    def from_response(cls, response: str, doc_id: str) -> NotionFetch:
        try:
            payload = json.loads(response)
            if not isinstance(payload, dict) or payload.get("is_error") or payload.get("isError"):
                raise ValueError
            text = payload["text"]
            if not isinstance(text, str) or any(text.count(tag) != 1 for tag in ("<content>", "</content>", "<properties>", "</properties>")):
                raise ValueError
            metadata = json.loads(_tag_content(text, "properties"))
            validate_properties(metadata, doc_id)
            if "적용일" not in metadata and "date:적용일:start" in metadata:
                metadata["적용일"] = metadata["date:적용일:start"]
            result = cls(properties=NotionProperties.model_validate(metadata), content=_tag_content(text, "content").removeprefix("\n"),
                         truncated=payload.get("truncated", False),
                         unknown_block_count=payload.get("unknown_block_count", 0))
            if result.truncated or result.unknown_block_count != 0 or payload.get("unknown_block_ids"):
                raise ValueError
            return result
        except NotionReadError:
            raise
        except (ValueError, TypeError, KeyError):
            raise NotionReadError(doc_id, "invalid_fetch") from None


class _BodyParser(HTMLParser):
    """허용 태그만 풀고 링크 노드는 자식까지 버린다. 문장과 공백은 보존한다."""

    discard = {"mention", "mention-user", "mention-page", "mention-database", "page", "database", "file"}
    unwrap = {"callout", "p", "b", "i", "u", "s", "strong", "em", "code", "span"}

    def __init__(self, body: str):
        super().__init__(convert_charrefs=False)
        self.parts: list[str] = []
        self.stack: list[str] = []
        self.hidden = 0
        self.source_lines = body.splitlines()

    def handle_starttag(self, tag, attrs):
        if tag == "br":
            in_table = self.source_lines[self.getpos()[0] - 1].startswith("|")
            self.handle_data(" " if in_table else "\n")
        elif self.hidden:
            self.stack.append(tag)
            self.hidden += 1
        elif tag in self.discard:
            self.stack.append(tag)
            self.hidden = 1
        elif tag in self.unwrap:
            self.stack.append(tag)
        else:
            raise ValueError

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag != "br":
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if not self.stack or self.stack.pop() != tag:
            raise ValueError
        if self.hidden:
            self.hidden -= 1
        if tag == "p":
            self.handle_data("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)

    def handle_entityref(self, name):
        self.handle_data(f"&{name};")

    def handle_charref(self, name):
        self.handle_data(f"&#{name};")

    def handle_comment(self, data):
        raise ValueError

    def handle_decl(self, decl):
        raise ValueError

    def unknown_decl(self, data):
        raise ValueError

    def handle_pi(self, data):
        raise ValueError


def to_knowledge_text(fetch: NotionFetch, entry: AllowEntry) -> str:
    try:
        props = fetch.properties
        if props.doc_id != entry.doc_id or props.access != "읽어도 됨":
            raise ValueError
        if fetch.truncated or fetch.unknown_block_count:
            raise ValueError
        body = fetch.content
        versions = re.findall(r"판\s+(v[^\s·<]+)", body.split("\n## ", 1)[0])
        if any(version != props.version for version in versions):
            raise ValueError
        if entry.section:
            headings = list(re.finditer(r"(?m)^(#{1,6}) +(\S[^\n]*)$", body))
            matches = [i for i, heading in enumerate(headings) if heading[2].strip() == entry.section]
            if len(matches) != 1:
                raise ValueError
            index = matches[0]
            heading = headings[index]
            end = next((h.start() for h in headings[index + 1:] if len(h[1]) <= len(heading[1])), len(body))
            body = body[heading.end():end].lstrip("\n")
            body = re.sub(r"(?m)^#{1,6}(?= )", lambda m: "#" * max(2, len(m[0]) - len(heading[1]) + 1), body)
        if "```" in body:
            raise NotionReadError(entry.doc_id, "unsupported_block")
        parser = _BodyParser(body)
        parser.feed(body)
        parser.close()
        if parser.stack:
            raise ValueError
        body = "".join(parser.parts)
        if entry.kind == "template":
            for line in body.splitlines():
                match = re.match(r"^\|\s*(ON-[^|\s]+)\s*\|", line)
                if match and not is_item_id(match[1]):
                    raise ValueError
        ids = tuple(dict.fromkeys(re.findall(rf"(?m)^\|\s*({ITEM_ID_EXTRACT.pattern})\s*\|", body))) if entry.kind == "template" else ()
        meta = {"id": entry.doc_id, "kind": entry.kind, "title": props.title,
                "source": f"notion:{entry.doc_id}", "version": props.version,
                "effective_from": props.effective_from.isoformat(), "item_ids": list(ids),
                "access_scope": "llm_allowed"}
        KnowledgeContent(**meta, body=body, path=Path(f"{entry.doc_id}.md"))
        return "---\n" + yaml.safe_dump(meta, allow_unicode=True, sort_keys=False) + "---\n" + body
    except NotionReadError:
        raise
    except (ValueError, TypeError):
        raise NotionReadError(entry.doc_id, "invalid_knowledge") from None


def write_snapshot(texts: dict[str, str], out_dir: Path, observed_at: datetime) -> Path:
    """검증을 모두 마친 디렉토리만 확정하고, 실패하면 이번 임시 산출물을 지운다."""
    out_dir = checked_path(out_dir)
    temp: Path | None = None
    committed = False
    doc_id = "notion"
    try:
        if out_dir.exists() or not texts or observed_at.tzinfo is None or observed_at.utcoffset() is None:
            raise ValueError
        if any(not DOC_ID.fullmatch(key) for key in texts):
            raise ValueError
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.mkdtemp(prefix=".notion-", dir=out_dir.parent))
        for doc_id, text in texts.items():
            # Attach the actual capture time only at the capture boundary.
            if not text.startswith('---\n'):
                raise ValueError
            _, header, body = text.split('---', 2)
            meta = yaml.safe_load(header)
            if not isinstance(meta, dict):
                raise ValueError
            if (('observed_kind' in meta and meta['observed_kind'] != 'observed')
                    or ('observed_precision' in meta and meta['observed_precision'] != 'second')):
                raise ValueError
            meta.update(observed_at=observed_at.isoformat(), observed_kind='observed',
                        observed_precision='second', observed_basis='manifest')
            doc = KnowledgeDoc(**meta, body=body.removeprefix('\n'), path=Path(f'{doc_id}.md'))
            (temp / f"{doc_id}.md").write_text(
                '---\n' + yaml.safe_dump(meta, allow_unicode=True, sort_keys=False) + '---\n' + doc.body,
                encoding="utf-8", newline="\n")
        kb = load_knowledge(temp)
        if {doc.id for doc in kb.docs} != set(texts):
            raise ValueError
        manifest = {"documents": {key: {"observed_at": observed_at.astimezone(ZoneInfo("Asia/Seoul")).isoformat()} for key in texts}}
        (temp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        temp.rename(out_dir)
        committed = True
        load_knowledge(out_dir)
        return out_dir
    except KnowledgePolicyError:
        if committed:
            shutil.rmtree(out_dir)
        raise
    except (OSError, ValueError, TypeError):
        if committed:
            shutil.rmtree(out_dir)
        raise NotionReadError(doc_id, "snapshot_failed") from None
    finally:
        if temp is not None and temp.exists():
            shutil.rmtree(temp)
