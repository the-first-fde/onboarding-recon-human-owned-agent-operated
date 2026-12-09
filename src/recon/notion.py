"""E8-20: 허용된 Notion MCP 도구의 권한 검사와 원문 수집."""
from __future__ import annotations

import json
import logging
import re
from asyncio import sleep
from contextlib import contextmanager
from pathlib import Path
from time import monotonic
from uuid import UUID

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from recon.access import require_mcp_context_exception
from recon.knowledge import KnowledgeKind
from recon.notion_normalize import DOC_ID, NotionFetch, NotionReadError, checked_path, validate_properties

QUERY_TOOL = "mcp__notion__notion-query-data-sources"
FETCH_TOOL = "mcp__notion__notion-fetch"
MODEL = "claude-haiku-5-5"
MCP_CONNECT_TIMEOUT_SECONDS = 30.0
MCP_STATUS_POLL_INTERVAL_SECONDS = 0.5
MAX_BUDGET_USD = 0.5
SYSTEM_PROMPT = (
    "You are a tool runner. You must make every tool call listed in the user message, "
    "one call at a time, in the listed order, with exactly the given arguments. "
    "Do not answer before all listed calls have returned. "
    "After the last call returns, reply with the single word DONE. "
    "Never call any other tool. Never summarize or repeat tool results."
)


@contextmanager
def _private_sdk_logs():
    # NOTSET 하위 로거도 SDK 부모 레벨을 상속하여 응답 진단 로그를 남기지 않는다.
    logger = logging.getLogger("claude_agent_sdk")
    previous_level = logger.level
    logger.setLevel(logging.CRITICAL + 1)
    try:
        yield
    finally:
        logger.setLevel(previous_level)


def _uuid(value: str) -> str:
    return str(UUID(value))


class AllowEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    doc_id: str
    page_id: str
    kind: KnowledgeKind
    section: str | None = Field(default=None, min_length=1)

    @field_validator("doc_id")
    @classmethod
    def safe_id(cls, value):
        if not DOC_ID.fullmatch(value):
            raise ValueError("invalid document ID")
        return value

    @field_validator("page_id")
    @classmethod
    def page_uuid(cls, value):
        return _uuid(value)


class Allowlist(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    data_source_id: str
    entries: tuple[AllowEntry, ...] = Field(min_length=1)

    @field_validator("data_source_id")
    @classmethod
    def source_uuid(cls, value):
        return _uuid(value)

    @model_validator(mode="after")
    def unique(self):
        if len({e.doc_id for e in self.entries}) != len(self.entries) or len({e.page_id for e in self.entries}) != len(self.entries):
            raise ValueError("duplicate entry")
        return self


class _AllowlistLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = [self.construct_object(key, deep=deep) for key, _ in node.value]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate key")
        return super().construct_mapping(node, deep=deep)


def load_allowlist(path: Path) -> Allowlist:
    path = checked_path(path)
    try:
        return Allowlist.model_validate(yaml.load(path.read_text(encoding="utf-8"), Loader=_AllowlistLoader))
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        raise NotionReadError("notion", "invalid_allowlist") from None


class NotionRow(BaseModel):
    model_config = ConfigDict(frozen=True)
    doc_id: str = Field(alias="문서 ID", min_length=1)
    version: str = Field(alias="판", min_length=1)
    effective_from: str = Field(alias="date:적용일:start", pattern=r"^\d{4}-\d{2}-\d{2}$")
    access: str = Field(alias="AI 열람")
    url: str


def _page_id(value: str) -> str:
    """Notion URL의 끝 UUID만 허용한다. 다른 호스트/쿼리 입력은 거부한다."""
    if not isinstance(value, str):
        raise ValueError
    if re.fullmatch(r"[0-9a-f]{32}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", value):
        return _uuid(value)
    match = re.fullmatch(r"https://(?:www\.notion\.so|notion\.so|app\.notion\.com)/(?:[^/?#\s]+/)*(?:[^/?#\s]+-)?([0-9a-f]{32})", value)
    if match:
        return _uuid(match[1])
    raise ValueError


class ReadSession:
    def __init__(self, allow: Allowlist, *, require_tool_exposure: bool = False):
        require_mcp_context_exception()
        self.allow = allow
        self.tool_exposure_verified = not require_tool_exposure
        self.query_completed = False
        self._require_query_completion = require_tool_exposure
        self.rows: dict[str, NotionRow] = {}
        self.raw: dict[str, str] = {}
        self.error: NotionReadError | None = None

    def _entry(self, args):
        if not isinstance(args, dict) or set(args) != {"id"}:
            raise ValueError
        page_id = _page_id(args["id"])
        return next(entry for entry in self.allow.entries if entry.page_id == page_id)

    def _query(self, args):
        if not isinstance(args, dict) or set(args) != {"data"}:
            raise ValueError
        data = args["data"]
        if not isinstance(data, dict) or type(data.get("limit")) is not int or args != _query_arguments(self.allow):
            raise ValueError

    async def guard_tool(self, input, tool_use_id=None, context=None):
        decision = "deny"
        reason = "unexpected"
        try:
            if not self.tool_exposure_verified:
                self.error = self.error or NotionReadError("notion", "tool_exposure_unverified")
            if self.error:
                raise ValueError
            name, args = input["tool_name"], input["tool_input"]
            if name == QUERY_TOOL:
                if self.query_completed:
                    reason = "query_after_completed"
                    raise ValueError
                try:
                    self._query(args)
                except ValueError:
                    reason = "query_args"
                    raise
            elif name == FETCH_TOOL:
                try:
                    entry = self._entry(args)
                except ValueError:
                    reason = "fetch_args"
                    raise
                except StopIteration:
                    reason = "fetch_not_allowlisted"
                    raise
                if (self._require_query_completion and not self.query_completed) or entry.doc_id not in self.rows:
                    reason = "fetch_before_query"
                    raise ValueError
            else:
                reason = "tool_not_allowed"
                raise ValueError
            decision = "allow"
        except Exception:
            self.error = self.error or NotionReadError("notion", "tool_denied:" + reason)
        return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": decision}}

    async def capture(self, input, tool_use_id=None, context=None):
        doc_id = "notion"
        try:
            if self.error:
                return {}
            name, args, response = input["tool_name"], input["tool_input"], input["tool_response"]
            if not isinstance(response, str):
                raise ValueError
            if name == QUERY_TOOL:
                self._query(args)
                payload = json.loads(response)
                if payload.get("is_error") or payload.get("isError") or payload.get("has_more") is not False:
                    raise ValueError
                rows = {}
                for entry in self.allow.entries:
                    doc_id = entry.doc_id
                    matches = [row for row in payload["results"] if row.get("문서 ID") == doc_id]
                    if len(matches) != 1:
                        raise ValueError
                    validate_properties(matches[0], doc_id)
                    if matches[0].get("AI 열람") != "읽어도 됨":
                        self.error = NotionReadError(doc_id, "access_denied")
                        return {}
                    row = NotionRow.model_validate(matches[0])
                    if _page_id(row.url) != entry.page_id:
                        raise ValueError
                    rows[doc_id] = row
                self.rows = rows
            elif name == FETCH_TOOL:
                entry = self._entry(args)
                doc_id = entry.doc_id
                row = self.rows[doc_id]
                fetch = NotionFetch.from_response(response, doc_id)
                props = fetch.properties
                if (props.doc_id, props.version, props.effective_from.isoformat(), props.access) != (row.doc_id, row.version, row.effective_from, row.access):
                    raise ValueError
                if doc_id in self.raw and self.raw[doc_id] != response:
                    raise ValueError
                self.raw[doc_id] = response
            else:
                raise ValueError
        except NotionReadError as error:
            self.error = error
        except Exception:
            self.error = NotionReadError(doc_id, "invalid_tool_result")
        return {}

    async def tool_failure(self, input, tool_use_id=None, context=None):
        self.error = NotionReadError("notion", "tool_failed")
        return {}

    def finish(self) -> dict[str, str]:
        if self.error:
            raise self.error
        for entry in self.allow.entries:
            if entry.doc_id not in self.raw:
                raise NotionReadError(entry.doc_id, "missing_document")
        return dict(self.raw)


def build_options(allow: Allowlist, session: ReadSession | None = None, disallowed: tuple[str, ...] = ()):
    require_mcp_context_exception()
    from claude_agent_sdk import ClaudeAgentOptions, HookMatcher
    session = session or ReadSession(allow)
    return ClaudeAgentOptions(
        mcp_servers={"notion": {"type": "http", "url": "https://mcp.notion.com/mcp"}},
        strict_mcp_config=True, tools=[], allowed_tools=[QUERY_TOOL, FETCH_TOOL],
        disallowed_tools=["Bash", "Read", "Write", "Edit", "Glob", "Grep", "WebFetch", "WebSearch", "Agent", "Task", *disallowed],
        permission_mode="dontAsk", setting_sources=[], model=MODEL, effort="low",
        # 세션 누적으로 세어도 조회 2턴 + 순차 fetch N+1턴을 수용한다.
        max_turns=2 + 2 * len(allow.entries), max_budget_usd=MAX_BUDGET_USD,
        system_prompt=SYSTEM_PROMPT,
        hooks={"PreToolUse": [HookMatcher(hooks=[session.guard_tool])],
               "PostToolUse": [HookMatcher(hooks=[session.capture])],
               "PostToolUseFailure": [HookMatcher(hooks=[session.tool_failure])]},
        stderr=lambda _: None,
    )


async def fetch_pages(allow: Allowlist) -> dict[str, str]:
    require_mcp_context_exception()
    with _private_sdk_logs():
        return await _fetch_pages(allow)


def _query_arguments(allow: Allowlist) -> dict:
    return {"data": {"mode": "rows", "data_source_url": "collection://" + allow.data_source_id,
                      "limit": 100, "filter": {"type": "group", "operator": "and", "filters": [
                          {"type": "property", "property": "문서 ID", "propertyType": "text", "operator": "is_not_empty"}
                      ]}}}


def _read_prompt(allow: Allowlist, *, query: bool) -> str:
    calls = ([(QUERY_TOOL, _query_arguments(allow))] if query else
             [(FETCH_TOOL, {"id": entry.page_id}) for entry in allow.entries])
    return "\n".join(f"{index}. {tool} {json.dumps(args, ensure_ascii=False)}" for index, (tool, args) in enumerate(calls, 1))


async def _wait_for_mcp_connected(client) -> dict:
    deadline = monotonic() + MCP_CONNECT_TIMEOUT_SECONDS
    while True:
        response = await client.get_mcp_status()
        servers = response.get("mcpServers", [])
        if len(servers) != 1 or servers[0].get("name") != "notion" or monotonic() > deadline:
            raise NotionReadError("notion", "mcp_unavailable")
        status = servers[0].get("status")
        if status == "connected":
            return servers[0]
        remaining = deadline - monotonic()
        if status != "pending" or remaining <= 0:
            raise NotionReadError("notion", "mcp_unavailable")
        await sleep(min(MCP_STATUS_POLL_INTERVAL_SECONDS, remaining))


async def _list_server_tools(allow: Allowlist) -> tuple[str, ...]:
    require_mcp_context_exception()
    from claude_agent_sdk import ClaudeSDKClient
    # 도구 목록 연결에는 질의를 보내지 않는다.
    async with ClaudeSDKClient(options=build_options(allow)) as client:
        server = await _wait_for_mcp_connected(client)
        tools = server.get("tools")
        if not isinstance(tools, list) or any(
            not isinstance(tool, dict) or not isinstance(tool.get("name"), str) or not tool["name"]
            for tool in tools
        ):
            raise NotionReadError("notion", "tool_exposure")
        names = tuple("mcp__notion__" + tool["name"] for tool in tools)
        if not {QUERY_TOOL, FETCH_TOOL} <= set(names):
            raise NotionReadError("notion", "tool_exposure")
        return names


async def _receive_read_response(client, session: ReadSession) -> None:
    from claude_agent_sdk import ResultMessage, SystemMessage
    completed = False
    async for message in client.receive_response():
        if session.error:
            raise session.error
        if isinstance(message, SystemMessage) and message.subtype == "init":
            tools = message.data.get("tools")
            if (not isinstance(tools, list) or any(not isinstance(tool, str) for tool in tools)
                    or {tool for tool in tools if tool.startswith("mcp__")} != {QUERY_TOOL, FETCH_TOOL}):
                session.error = NotionReadError("notion", "tool_exposure")
                raise session.error
            session.tool_exposure_verified = True
        if isinstance(message, ResultMessage):
            if message.is_error:
                raise NotionReadError("notion", "session_failed")
            completed = True
    if session.error:
        raise session.error
    if not session.tool_exposure_verified:
        raise NotionReadError("notion", "tool_exposure_unverified")
    if not completed:
        raise NotionReadError("notion", "session_incomplete")


async def _fetch_pages(allow: Allowlist) -> dict[str, str]:
    require_mcp_context_exception()
    session = ReadSession(allow, require_tool_exposure=True)
    try:
        try:
            from claude_agent_sdk import ClaudeSDKClient
        except ImportError:
            raise NotionReadError("notion", "sdk_missing") from None
        server_tools = await _list_server_tools(allow)
        disallowed = tuple(tool for tool in server_tools if tool not in {QUERY_TOOL, FETCH_TOOL})
        async with ClaudeSDKClient(options=build_options(allow, session, disallowed)) as client:
            await _wait_for_mcp_connected(client)
            await client.query(_read_prompt(allow, query=True))
            await _receive_read_response(client, session)
            for entry in allow.entries:
                if entry.doc_id not in session.rows:
                    raise NotionReadError(entry.doc_id, "missing_document")
            session.query_completed = True
            await client.query(_read_prompt(allow, query=False))
            await _receive_read_response(client, session)
        return session.finish()
    except NotionReadError:
        raise
    except Exception:
        if session.error:
            raise session.error from None
        raise NotionReadError("notion", "session_failed") from None
