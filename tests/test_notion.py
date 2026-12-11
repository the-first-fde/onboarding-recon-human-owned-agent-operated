"""E8-20: 합성 MCP 문자열과 가짜 클라이언트만 사용하는 읽기 어댑터 테스트."""
import asyncio
import json
import logging
import sys
from types import SimpleNamespace
from datetime import datetime, timezone

import pytest

from recon.knowledge import load_knowledge
from recon.drafter import template_headers, template_sections
from recon.notion import AllowEntry, Allowlist, ReadSession, build_options, fetch_pages, load_allowlist
from recon.notion_normalize import NotionFetch, NotionReadError, to_knowledge_text, write_snapshot


PAGE = "11111111-1111-4111-8111-111111111111"
SOURCE = "22222222-2222-4222-8222-222222222222"
ENTRY = AllowEntry(doc_id="synthetic-checklist", page_id=PAGE, kind="template", section="4. 체크리스트")
ALLOW = Allowlist(data_source_id=SOURCE, entries=(ENTRY,))
QUERY = "mcp__notion__notion-query-data-sources"
FETCH = "mcp__notion__notion-fetch"
PROPS = {
    "문서 ID": ENTRY.doc_id, "판": "v1", "date:적용일:start": "2026-01-01",
    "date:적용일:is_datetime": False, "제목": "합성 양식", "AI 열람": "읽어도 됨",
    "url": "https://www.notion.so/" + PAGE.replace("-", ""),
    "userDefined:URL": "https://example.invalid/synthetic",
    "상위 항목": ["synthetic-parent"], "하위 항목": ["synthetic-child"],
    "인사팀 Project": ["synthetic-project"], "업무 분류": "synthetic-category",
    "업데이트": "2026-01-02",
}
BODY = "판 v1 · 2026-01-01\n## 1. 설명\n설명만\n## 4. 체크리스트\n### 준비\n| ID | 항목 | 기준일 | 담당 (함께) | 완료 기준 | 비고 |\n| --- | --- | --- | --- | --- | --- |\n| ON-01 | 합성 항목 | D-1 | 가상팀 | 확인 | <callout><p>원문 그대로</p></callout><mention-user>PRIVATE</mention-user> |\n## 5. 기타\n<toggle>변경 기록</toggle>"


@pytest.fixture(autouse=True)
def accepted_mcp_context_exception(monkeypatch):
    """Exercise existing synthetic SDK fixtures under explicit exception only."""
    monkeypatch.setenv("RECON_MCP_CONTEXT_EXCEPTION", "accepted")


@pytest.fixture(autouse=True)
def synthetic_sdk(monkeypatch, request):
    if request.node.name == "test_real_sdk_options_only":
        return  # R5만 실제 SDK의 옵션 자료형을 검사한다.
    # 실제 SDK를 가져오거나 프로세스를 실행하지 않는다.
    class Options(SimpleNamespace):
        pass
    class Result(SimpleNamespace):
        pass
    class System(SimpleNamespace):
        pass
    class UnpatchedClient:
        def __init__(self, **kwargs):
            pytest.fail("a synthetic client must be installed")
    sdk = SimpleNamespace(ClaudeAgentOptions=Options, HookMatcher=Options,
                          ResultMessage=Result, SystemMessage=System,
                          ClaudeSDKClient=UnpatchedClient)
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", sdk)
    return sdk


def server_tools(*extra):
    return [{"name": name.removeprefix("mcp__notion__")} for name in (QUERY, FETCH, *extra)]


def init_message(sdk, tools=None):
    return sdk.SystemMessage(subtype="init", data={"tools": [QUERY, FETCH] if tools is None else tools})


@pytest.fixture(autouse=True)
def notion_output_root(monkeypatch, tmp_path):
    import recon.notion_normalize as normalize
    monkeypatch.setattr(normalize, "OUT_ROOT", tmp_path, raising=False)


def _symlink_or_skip(link, target, **kw):
    try:
        link.symlink_to(target, **kw)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable")


def raw(body=BODY, props=None, **changes):
    return json.dumps({"text": "<properties>" + json.dumps(PROPS if props is None else props) + "</properties>\n<content>" + body + "</content>", **changes})


def rows(access="읽어도 됨", **changes):
    return json.dumps({"results": [PROPS | {"AI 열람": access} | changes], "has_more": False})


def pre(session, tool, args):
    return asyncio.run(session.guard_tool({"tool_name": tool, "tool_input": args}, "tool-1", {}))


def capture(session, tool, args, response):
    return asyncio.run(session.capture({"tool_name": tool, "tool_input": args, "tool_response": response}, "tool-1", {}))


def query_args():
    return instructed_query_args()


def authorize(session):
    assert pre(session, QUERY, query_args())["hookSpecificOutput"]["permissionDecision"] == "allow"
    capture(session, QUERY, query_args(), rows())


@pytest.mark.parametrize(("tool", "args", "reason"), [
    ("PRIVATE-tool", {"PRIVATE": PAGE}, "tool_not_allowed"),
    (QUERY, {"data": {"PRIVATE": SOURCE}}, "query_args"),
    (QUERY, None, "query_args"),
    (FETCH, {"id": PAGE, "PRIVATE": SOURCE}, "fetch_args"),
    (FETCH, {"id": "PRIVATE"}, "fetch_args"),
    (FETCH, {"id": None}, "fetch_args"),
    (FETCH, {"id": "33333333-3333-4333-8333-333333333333"}, "fetch_not_allowlisted"),
    (FETCH, {"id": PAGE}, "fetch_before_query"),
])
def test_guard_denial_reason_is_sanitized_and_preserved(tool, args, reason, caplog):
    caplog.set_level(logging.DEBUG)
    session = ReadSession(ALLOW)
    assert pre(session, tool, args)["hookSpecificOutput"]["permissionDecision"] == "deny"
    error = session.error
    assert error.doc_id == "notion"
    assert error.code == "tool_denied:" + reason
    assert str(error) == "notion: tool_denied:" + reason
    assert all(value not in str(error) + caplog.text for value in ("PRIVATE", PAGE, SOURCE, "33333333-3333-4333-8333-333333333333"))
    for later_tool, later_args in [(QUERY, query_args()), (FETCH, {"id": PAGE}), ("Bash", {})]:
        assert pre(session, later_tool, later_args)["hookSpecificOutput"]["permissionDecision"] == "deny"
        assert session.error is error
    with pytest.raises(NotionReadError) as caught:
        session.finish()
    assert caught.value is error


@pytest.mark.parametrize("payload", [None, {}, {"tool_name": QUERY}])
def test_malformed_guard_input_is_unexpected(payload):
    session = ReadSession(ALLOW)
    result = asyncio.run(session.guard_tool(payload))
    assert result["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert str(session.error) == "notion: tool_denied:unexpected"


@pytest.mark.parametrize("person", [None, "", [], "[]"])
def test_empty_person_property_allows_fetch(person):
    session = ReadSession(ALLOW)
    capture(session, QUERY, query_args(), rows(**{"담당자": person}))
    assert session.error is None
    assert pre(session, FETCH, {"id": PAGE})["hookSpecificOutput"]["permissionDecision"] == "allow"
    capture(session, FETCH, {"id": PAGE}, raw())
    assert session.finish() == {ENTRY.doc_id: raw()}


@pytest.mark.parametrize("person", ["PRIVATE", ["PRIVATE"], {"name": "PRIVATE"}, 123])
def test_person_property_blocks_fetch_and_snapshot(monkeypatch, tmp_path, capsys, caplog, person):
    from scripts import fetch_notion
    caplog.set_level(logging.DEBUG)
    session = ReadSession(ALLOW)
    fetch_calls = []

    async def synthetic_fetch(allow):
        await session.capture({"tool_name": QUERY, "tool_input": query_args(), "tool_response": rows(**{"담당자": person})})
        assert session.rows == {}
        assert session.error.doc_id == ENTRY.doc_id
        assert session.error.code == "person_property_present"
        decision = await session.guard_tool({"tool_name": FETCH, "tool_input": {"id": PAGE}})
        if decision["hookSpecificOutput"]["permissionDecision"] == "allow":
            fetch_calls.append(PAGE)
            await session.capture({"tool_name": FETCH, "tool_input": {"id": PAGE}, "tool_response": raw()})
        return session.finish()

    monkeypatch.setattr(fetch_notion, "load_allowlist", lambda _: ALLOW)
    monkeypatch.setattr(fetch_notion, "fetch_pages", synthetic_fetch)
    out = tmp_path / "snapshot"
    assert fetch_notion.main(["--allowlist", "synthetic.yaml", "--out", str(out)]) == 1
    assert fetch_calls == [] and session.raw == {}
    assert not out.exists() and list(tmp_path.iterdir()) == []
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == "synthetic-checklist: person_property_present\n"
    assert "PRIVATE" not in caplog.text
    with pytest.raises(NotionReadError, match="^synthetic-checklist: person_property_present$"):
        session.finish()


def test_missing_query_person_property_allows_fetch(caplog):
    caplog.set_level(logging.DEBUG)
    payload = json.loads(rows())
    payload["results"][0].pop("담당자", None)
    session = ReadSession(ALLOW)
    capture(session, QUERY, query_args(), json.dumps(payload))
    assert session.error is None
    assert pre(session, FETCH, {"id": PAGE})["hookSpecificOutput"]["permissionDecision"] == "allow"
    capture(session, FETCH, {"id": PAGE}, raw())
    assert session.finish() == {ENTRY.doc_id: raw()}
    assert "PRIVATE" not in caplog.text


@pytest.mark.parametrize("person", ["PRIVATE", ["PRIVATE"], {"name": "PRIVATE"}, 123])
def test_fetch_person_property_rejected_without_snapshot(monkeypatch, tmp_path, capsys, caplog, person):
    from scripts import fetch_notion
    caplog.set_level(logging.DEBUG)
    response = raw(props=PROPS | {"담당자": person})
    with pytest.raises(NotionReadError, match="^synthetic-checklist: person_property_present$"):
        NotionFetch.from_response(response, ENTRY.doc_id)
    session = ReadSession(ALLOW)

    async def synthetic_fetch(allow):
        await session.capture({"tool_name": QUERY, "tool_input": query_args(), "tool_response": rows()})
        await session.capture({"tool_name": FETCH, "tool_input": {"id": PAGE}, "tool_response": response})
        return session.finish()

    monkeypatch.setattr(fetch_notion, "load_allowlist", lambda _: ALLOW)
    monkeypatch.setattr(fetch_notion, "fetch_pages", synthetic_fetch)
    out = tmp_path / "snapshot"
    assert fetch_notion.main(["--allowlist", "synthetic.yaml", "--out", str(out)]) == 1
    assert session.raw == {} and not out.exists() and list(tmp_path.iterdir()) == []
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == "synthetic-checklist: person_property_present\n"
    assert "PRIVATE" not in caplog.text


@pytest.mark.parametrize("person", [None, "", [], "[]"])
def test_empty_fetch_person_property_and_populated_relations_allowed(person):
    relations = {"상위 항목": ["synthetic-parent"], "인사팀 Project": ["synthetic-project"]}
    session = ReadSession(ALLOW)
    capture(session, QUERY, query_args(), rows(**relations))
    assert pre(session, FETCH, {"id": PAGE})["hookSpecificOutput"]["permissionDecision"] == "allow"
    response = raw(props=PROPS | relations | {"담당자": person})
    capture(session, FETCH, {"id": PAGE}, response)
    assert session.finish() == {ENTRY.doc_id: response}
    text = to_knowledge_text(NotionFetch.from_response(response, ENTRY.doc_id), ENTRY)
    assert "synthetic-parent" not in text and "synthetic-project" not in text


@pytest.mark.parametrize("boundary", ["query", "fetch"])
@pytest.mark.parametrize("key", ["작성자", "담당자 (정)"])
@pytest.mark.parametrize("value", ["PRIVATE", None])
def test_unknown_property_rejected_without_snapshot(monkeypatch, tmp_path, capsys, caplog, boundary, key, value):
    from scripts import fetch_notion
    caplog.set_level(logging.DEBUG)
    session = ReadSession(ALLOW)
    fetch_calls = []

    async def synthetic_fetch(allow):
        query_response = rows(**{key: value}) if boundary == "query" else rows()
        await session.capture({"tool_name": QUERY, "tool_input": query_args(), "tool_response": query_response})
        decision = await session.guard_tool({"tool_name": FETCH, "tool_input": {"id": PAGE}})
        if decision["hookSpecificOutput"]["permissionDecision"] == "allow":
            fetch_calls.append(PAGE)
            await session.capture({"tool_name": FETCH, "tool_input": {"id": PAGE}, "tool_response": raw(props=PROPS | {key: value})})
        return session.finish()

    monkeypatch.setattr(fetch_notion, "load_allowlist", lambda _: ALLOW)
    monkeypatch.setattr(fetch_notion, "fetch_pages", synthetic_fetch)
    out = tmp_path / "snapshot"
    assert fetch_notion.main(["--allowlist", "synthetic.yaml", "--out", str(out)]) == 1
    assert fetch_calls == ([] if boundary == "query" else [PAGE])
    assert session.raw == {} and not out.exists() and list(tmp_path.iterdir()) == []
    output = capsys.readouterr()
    assert output.out == "" and output.err == "synthetic-checklist: unknown_property\n"
    assert "PRIVATE" not in caplog.text and key not in caplog.text


@pytest.mark.parametrize("boundary", ["query", "fetch"])
@pytest.mark.parametrize(("person", "expected"), [("PRIVATE", "person_property_present"), (None, "unknown_property")])
def test_property_checks_precede_access_check(boundary, person, expected):
    props = {"담당자": person, "작성자": "PRIVATE", "AI 열람": "읽지 않음"}
    if boundary == "query":
        session = ReadSession(ALLOW)
        capture(session, QUERY, query_args(), rows(**props))
        with pytest.raises(NotionReadError, match=f"^synthetic-checklist: {expected}$"):
            session.finish()
    else:
        with pytest.raises(NotionReadError, match=f"^synthetic-checklist: {expected}$"):
            NotionFetch.from_response(raw(props=PROPS | props), ENTRY.doc_id)


def test_unknown_properties_on_unselected_query_rows_are_ignored():
    payload = json.loads(rows())
    payload["results"].append({"문서 ID": "synthetic-unselected", "작성자": "PRIVATE"})
    session = ReadSession(ALLOW)
    capture(session, QUERY, query_args(), json.dumps(payload))
    assert session.error is None and set(session.rows) == {ENTRY.doc_id}
    capture(session, FETCH, {"id": PAGE}, raw())
    assert session.finish() == {ENTRY.doc_id: raw()}


@pytest.mark.parametrize("boundary", ["allowlist", "snapshot"])
@pytest.mark.parametrize("location", ["file", "parent", "root"])
@pytest.mark.parametrize("kind", ["symlink", "junction"])
def test_notion_paths_reject_simulated_links(monkeypatch, tmp_path, boundary, location, kind):
    from pathlib import Path
    import recon.notion_normalize as normalize
    root = tmp_path / "out"
    path = root / "parent" / "target"
    link = {"file": path, "parent": path.parent, "root": root}[location]
    monkeypatch.setattr(normalize, "OUT_ROOT", root)
    monkeypatch.setattr(Path, "is_symlink", lambda self: kind == "symlink" and self == link)
    monkeypatch.setattr(normalize, "_is_junction", lambda self: kind == "junction" and self == link, raising=False)
    with pytest.raises(NotionReadError, match="^notion: invalid_path$"):
        if boundary == "allowlist":
            load_allowlist(path)
        else:
            text = to_knowledge_text(NotionFetch.from_response(raw(), ENTRY.doc_id), ENTRY)
            write_snapshot({ENTRY.doc_id: text}, path, datetime.now(timezone.utc))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("result", [False, True])
def test_junction_detection_uses_path_api(monkeypatch, tmp_path, result):
    from pathlib import Path
    import recon.notion_normalize as normalize
    monkeypatch.setattr(Path, "is_junction", lambda self: result, raising=False)
    assert normalize._is_junction(tmp_path) is result


@pytest.mark.parametrize("tag", [None, 0, 0xA0000003, 0xA000000C])
def test_junction_detection_fallback(monkeypatch, tmp_path, tag):
    from pathlib import Path
    from types import SimpleNamespace
    import recon.notion_normalize as normalize
    monkeypatch.delattr(Path, "is_junction", raising=False)
    metadata = SimpleNamespace() if tag is None else SimpleNamespace(st_reparse_tag=tag)
    with monkeypatch.context() as patch:
        patch.setattr(normalize.os, "lstat", lambda path: metadata)
        assert normalize._is_junction(tmp_path) is (tag == 0xA0000003)


def test_junction_fallback_missing_path_is_not_junction(monkeypatch, tmp_path):
    from pathlib import Path
    import recon.notion_normalize as normalize
    monkeypatch.delattr(Path, "is_junction", raising=False)
    assert normalize._is_junction(tmp_path / "missing") is False


@pytest.mark.skipif(sys.platform != "win32", reason="Windows junction requires Windows")
def test_notion_paths_reject_real_junction(monkeypatch, tmp_path):
    import _winapi
    import recon.notion_normalize as normalize
    target = tmp_path / "target"
    target.mkdir()
    root = tmp_path / "out"
    root.mkdir()
    junction = root / "junction"
    _winapi.CreateJunction(str(target), str(junction))
    monkeypatch.setattr(normalize, "OUT_ROOT", root)
    try:
        with pytest.raises(NotionReadError, match="^notion: invalid_path$"):
            load_allowlist(junction / "allow.yaml")
        with pytest.raises(NotionReadError, match="^notion: invalid_path$"):
            write_snapshot({ENTRY.doc_id: "PRIVATE"}, junction / "snapshot", datetime.now(timezone.utc))
        assert list(target.iterdir()) == []
    finally:
        junction.rmdir()


def test_normalization_snapshot_contract(tmp_path):
    text = to_knowledge_text(NotionFetch.from_response(raw(), ENTRY.doc_id), ENTRY)
    out = write_snapshot({ENTRY.doc_id: text}, tmp_path / "snapshot", datetime(2026, 12, 2, tzinfo=timezone.utc))
    doc, = load_knowledge(out).docs
    assert doc.body.lstrip().startswith("## 준비")
    assert doc.item_ids == ("ON-01",)
    assert template_headers(doc) == ("ID", "항목", "기준일", "담당 (함께)", "완료 기준", "비고")
    assert template_sections(doc) == (("준비", ("ON-01",)),)
    assert doc.source == "notion:synthetic-checklist"
    assert doc.access_scope == "llm_allowed"
    assert "원문 그대로" in doc.body
    for excluded in ("PRIVATE", "설명만", "변경 기록", PAGE, "notion.so", "<callout>"):
        assert excluded not in text
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["documents"][ENTRY.doc_id]["observed_at"] == "2026-12-02T09:00:00+09:00"


@pytest.mark.parametrize("changes", [{"truncated": True}, {"unknown_block_count": 1}, {"is_error": True}, {"text": "PRIVATE"}, {"truncated": "false"}])
def test_bad_fetch(changes):
    with pytest.raises(NotionReadError) as caught:
        NotionFetch.from_response(raw(**changes), ENTRY.doc_id)
    assert "PRIVATE" not in str(caught.value)


@pytest.mark.parametrize("props", [PROPS | {"판": "v2"}, PROPS | {"문서 ID": "other"}, PROPS | {"AI 열람": "항목 상태만"}, {k: v for k, v in PROPS.items() if k != "date:적용일:start"}])
def test_bad_properties(props):
    with pytest.raises(NotionReadError):
        to_knowledge_text(NotionFetch.from_response(raw(props=props), ENTRY.doc_id), ENTRY)


@pytest.mark.parametrize("body", [BODY.replace("## 4. 체크리스트", "## 없음"), BODY.replace("원문 그대로", "<unknown>PRIVATE</unknown>"), BODY.replace("</callout>", "")])
def test_bad_body(body):
    with pytest.raises(NotionReadError):
        to_knowledge_text(NotionFetch.from_response(raw(body), ENTRY.doc_id), ENTRY)


def test_policy_links_and_tags():
    entry = AllowEntry(doc_id=ENTRY.doc_id, page_id=PAGE, kind="policy")
    body = '판 v1\n# 정책\n- 유지\n<callout>문단</callout><p>계속</p><page url="private">PRIVATE</page><database>PRIVATE</database><file>PRIVATE</file><mention>PRIVATE</mention>'
    text = to_knowledge_text(NotionFetch.from_response(raw(body), entry.doc_id), entry)
    assert "PRIVATE" not in text
    assert "- 유지" in text and "문단" in text
    assert "item_ids: []" in text


def test_options_and_fail_closed_guard():
    pytest.importorskip("claude_agent_sdk")
    session = ReadSession(ALLOW)
    options = build_options(ALLOW, session)
    assert options.strict_mcp_config and options.tools == []
    assert options.permission_mode == "dontAsk"
    assert options.setting_sources == [] and set(options.allowed_tools) == {QUERY, FETCH}
    assert set(options.mcp_servers) == {"notion"}
    assert {"Bash", "Read", "Write", "Edit", "Glob", "Grep", "WebFetch", "WebSearch", "Agent", "Task"} <= set(options.disallowed_tools)
    for tool, args in [("Bash", {}), ("mcp__notion__notion-update-page", {"id": PAGE}), (FETCH, {"id": PAGE}), (QUERY, {"data": {"mode": "sql", "query": "SELECT *"}}), (QUERY, {"data": {"mode": "rows", "data_source_url": "collection://other"}})]:
        isolated = ReadSession(ALLOW)
        assert pre(isolated, tool, args)["hookSpecificOutput"]["permissionDecision"] == "deny"
    authorize(session)
    assert pre(session, FETCH, {"id": PAGE})["hookSpecificOutput"]["permissionDecision"] == "allow"
    assert pre(ReadSession(ALLOW), FETCH, {"id": PAGE, "include_discussions": True})["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert pre(session, FETCH, {"id": "other"})["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_read_session_model_and_instructions():
    pytest.importorskip("claude_agent_sdk")
    from recon import notion
    options = build_options(ALLOW)
    assert options.model == "claude-haiku-5-5"
    assert options.effort == "low"
    expected = (
        "You are a tool runner. You must make every tool call listed in the user message, "
        "one call at a time, in the listed order, with exactly the given arguments. "
        "Do not answer before all listed calls have returned. "
        "After the last call returns, reply with the single word DONE. "
        "Never call any other tool. Never summarize or repeat tool results."
    )
    assert options.system_prompt == expected
    assert notion.SYSTEM_PROMPT == expected
    assert BODY not in options.system_prompt


def instructed_query_args():
    return {"data": {"mode": "rows", "data_source_url": "collection://" + SOURCE,
                     "limit": 100, "filter": {"type": "group", "operator": "and", "filters": [
                         {"type": "property", "property": "문서 ID", "propertyType": "text", "operator": "is_not_empty"}
                     ]}}}


def test_instructed_query_filter_is_allowed():
    session = ReadSession(ALLOW)
    assert pre(session, QUERY, instructed_query_args())["hookSpecificOutput"]["permissionDecision"] == "allow"
    capture(session, QUERY, instructed_query_args(), rows())
    assert pre(session, FETCH, {"id": PAGE})["hookSpecificOutput"]["permissionDecision"] == "allow"


@pytest.mark.parametrize("tag", ["b", "i", "u", "s", "strong", "em", "code", "span"])
def test_inline_formatting_preserves_inner_text(tag, tmp_path):
    body = BODY.replace("합성 항목", f'<{tag} data-private="PRIVATE">합성 항목</{tag}>')
    text = to_knowledge_text(NotionFetch.from_response(raw(body), ENTRY.doc_id), ENTRY)
    baseline = to_knowledge_text(NotionFetch.from_response(raw(), ENTRY.doc_id), ENTRY)
    assert text == baseline
    out = write_snapshot({ENTRY.doc_id: text}, tmp_path / "snapshot", datetime.now(timezone.utc))
    assert template_headers(load_knowledge(out).docs[0]) == ("ID", "항목", "기준일", "담당 (함께)", "완료 기준", "비고")


@pytest.mark.parametrize("br", ["<br>", "<br/>", "<br />"])
def test_nested_formatting_and_breaks(br):
    body = BODY.replace("원문 그대로", f"<b>원문 <em>그대로</em>{br}다음 줄</b>")
    text = to_knowledge_text(NotionFetch.from_response(raw(body), ENTRY.doc_id), ENTRY)
    assert "원문 그대로 다음 줄" in text
    assert "<b>" not in text and "<br" not in text


def test_break_in_discarded_mention_stays_discarded():
    body = BODY.replace("PRIVATE", "PRIVATE<br/><b>PRIVATE</b>")
    text = to_knowledge_text(NotionFetch.from_response(raw(body), ENTRY.doc_id), ENTRY)
    assert text == to_knowledge_text(NotionFetch.from_response(raw(), ENTRY.doc_id), ENTRY)


@pytest.mark.parametrize("access", ["항목 상태만", "읽지 않음", "", None])
def test_restricted_rows_never_authorize_fetch(access):
    session = ReadSession(ALLOW)
    capture(session, QUERY, query_args(), rows(access))
    assert pre(session, FETCH, {"id": PAGE})["hookSpecificOutput"]["permissionDecision"] == "deny"
    with pytest.raises(NotionReadError) as caught:
        session.finish()
    assert caught.value.code == "access_denied"
    assert str(caught.value) == f"{ENTRY.doc_id}: access_denied"


def test_raw_capture_and_missing_document():
    session = ReadSession(ALLOW)
    authorize(session)
    with pytest.raises(NotionReadError):
        session.finish()
    original = raw()
    capture(session, FETCH, {"id": PAGE}, original)
    assert session.finish() == {ENTRY.doc_id: original}


@pytest.mark.parametrize("response", ["PRIVATE", rows(url="https://www.notion.so/other"), rows(판="v2"), json.dumps({"results": [], "has_more": True})])
def test_query_or_fetch_validation_failure(response):
    session = ReadSession(ALLOW)
    capture(session, QUERY, query_args(), response)
    capture(session, FETCH, {"id": PAGE}, raw())
    with pytest.raises(NotionReadError) as caught:
        session.finish()
    assert "PRIVATE" not in str(caught.value)
    assert caught.value.code == "invalid_tool_result"


def test_snapshot_atomic_validation(tmp_path):
    out = tmp_path / "snapshot"
    with pytest.raises(NotionReadError):
        write_snapshot({ENTRY.doc_id: "PRIVATE"}, out, datetime.now(timezone.utc))
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []


def test_existing_snapshot_is_preserved(tmp_path):
    out = tmp_path / "snapshot"
    out.mkdir()
    (out / "existing").write_text("synthetic", encoding="utf-8")
    text = to_knowledge_text(NotionFetch.from_response(raw(), ENTRY.doc_id), ENTRY)
    with pytest.raises(NotionReadError):
        write_snapshot({ENTRY.doc_id: text}, out, datetime.now(timezone.utc))
    assert (out / "existing").read_text(encoding="utf-8") == "synthetic"


def test_one_missing_row_denies_all_fetches():
    other = AllowEntry(doc_id="synthetic-policy", page_id="33333333-3333-4333-8333-333333333333", kind="policy")
    session = ReadSession(Allowlist(data_source_id=SOURCE, entries=(ENTRY, other)))
    capture(session, QUERY, query_args(), rows())
    assert pre(session, FETCH, {"id": PAGE})["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert not session.raw


def test_tool_failure_is_fatal():
    session = ReadSession(ALLOW)
    authorize(session)
    asyncio.run(session.tool_failure({"error": "PRIVATE"}))
    with pytest.raises(NotionReadError, match="tool_failed"):
        session.finish()


def test_allowlist(tmp_path):
    path = tmp_path / "allow.yaml"
    path.write_text(f"data_source_id: {SOURCE}\nentries:\n  - doc_id: synthetic-checklist\n    page_id: {PAGE}\n    kind: template\n    section: 4. 체크리스트\n", encoding="utf-8")
    assert load_allowlist(path) == ALLOW
    path.write_text(path.read_text(encoding="utf-8") + f"  - doc_id: synthetic-checklist\n    page_id: {PAGE}\n    kind: template\n", encoding="utf-8")
    with pytest.raises(NotionReadError):
        load_allowlist(path)


def test_duplicate_yaml_keys_rejected(tmp_path):
    path = tmp_path / "allow.yaml"
    path.write_text(f"data_source_id: {SOURCE}\ndata_source_id: {SOURCE}\nentries:\n  - doc_id: synthetic-checklist\n    page_id: {PAGE}\n    kind: template\n", encoding="utf-8")
    with pytest.raises(NotionReadError):
        load_allowlist(path)


@pytest.mark.parametrize("value", [0, "20260101", "2026-1-1", "2026-02-30"])
def test_non_iso_effective_date_rejected(value):
    with pytest.raises(NotionReadError):
        NotionFetch.from_response(raw(props=PROPS | {"적용일": value}), ENTRY.doc_id)


@pytest.fixture
def mcp_clock(monkeypatch):
    import recon.notion as notion
    clock = {"now": 100.0, "sleeps": []}
    async def fake_sleep(seconds):
        assert 0 < seconds <= 1
        clock["sleeps"].append(seconds)
        clock["now"] += seconds
    monkeypatch.setattr(notion, "monotonic", lambda: clock["now"], raising=False)
    monkeypatch.setattr(notion, "sleep", fake_sleep, raising=False)
    return clock


def test_mcp_wait_constants():
    import recon.notion as notion
    assert notion.MCP_CONNECT_TIMEOUT_SECONDS == 30
    assert 0 < notion.MCP_STATUS_POLL_INTERVAL_SECONDS <= 1


@pytest.mark.parametrize("initial_pending", [False, True])
@pytest.mark.parametrize("status", ["needs-auth", "failed", "pending", "disabled"])
def test_disconnected_mcp_never_queries(monkeypatch, status, initial_pending, mcp_clock):
    claude_agent_sdk = pytest.importorskip("claude_agent_sdk")
    status_calls = []
    class FakeClient:
        def __init__(self, options):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def get_mcp_status(self):
            current = "pending" if initial_pending and not status_calls else status
            status_calls.append(current)
            return {"mcpServers": [{"name": "notion", "status": current}]}
        async def query(self, prompt):
            pytest.fail("disconnected MCP must not receive a prompt")
    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", FakeClient)
    with pytest.raises(NotionReadError, match="mcp_unavailable"):
        asyncio.run(fetch_pages(ALLOW))
    if status == "pending":
        assert len(status_calls) > 1
        assert sum(mcp_clock["sleeps"]) == 30
        assert mcp_clock["now"] == 130
    else:
        assert len(status_calls) == 1 + int(initial_pending)
        assert len(mcp_clock["sleeps"]) == int(initial_pending)


@pytest.mark.parametrize("outcome", ["error", "exception", "incomplete", "missing"])
def test_failed_sessions_are_sanitized(monkeypatch, outcome, capsys, caplog):
    claude_agent_sdk = pytest.importorskip("claude_agent_sdk")
    import logging
    caplog.set_level(logging.DEBUG)
    class FakeClient:
        def __init__(self, options):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def get_mcp_status(self):
            return {"mcpServers": [{"name": "notion", "status": "connected", "tools": server_tools()}]}
        async def query(self, prompt):
            logging.getLogger("claude_agent_sdk._internal.query").error("PRIVATE credential body")
            if outcome == "exception":
                raise RuntimeError("PRIVATE credential body")
        async def receive_response(self):
            yield init_message(claude_agent_sdk)
            if outcome == "incomplete":
                return
            yield claude_agent_sdk.ResultMessage(subtype="success", duration_ms=0, duration_api_ms=0, is_error=outcome == "error", num_turns=1, session_id="synthetic", result="PRIVATE")
    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", FakeClient)
    with pytest.raises(NotionReadError) as caught:
        asyncio.run(fetch_pages(ALLOW))
    assert "PRIVATE" not in str(caught.value)
    assert "PRIVATE" not in str(capsys.readouterr())
    assert "PRIVATE" not in caplog.text


def test_cli_failure_has_no_snapshot(monkeypatch, tmp_path, capsys):
    from scripts import fetch_notion
    async def failed_fetch(allow):
        raise NotionReadError(ENTRY.doc_id, "tool_failed")
    monkeypatch.setattr(fetch_notion, "load_allowlist", lambda _: ALLOW)
    monkeypatch.setattr(fetch_notion, "fetch_pages", failed_fetch)
    out = tmp_path / "snapshot"
    assert fetch_notion.main(["--allowlist", "synthetic.yaml", "--out", str(out)]) == 1
    assert not out.exists()
    assert capsys.readouterr().err == "synthetic-checklist: tool_failed\n"


def test_cli_success_uses_captured_raw(monkeypatch, tmp_path, capsys):
    from scripts import fetch_notion
    async def synthetic_fetch(allow):
        return {ENTRY.doc_id: raw()}
    monkeypatch.setattr(fetch_notion, "load_allowlist", lambda _: ALLOW)
    monkeypatch.setattr(fetch_notion, "fetch_pages", synthetic_fetch)
    out = tmp_path / "snapshot"
    assert fetch_notion.main(["--allowlist", "synthetic.yaml", "--out", str(out)]) == 0
    assert len(load_knowledge(out).docs) == 1
    assert capsys.readouterr().out == "documents: 1\n"


@pytest.mark.parametrize("extra_page", [False, True])
@pytest.mark.parametrize("pending_count", [0, 2])
def test_fake_session_only(monkeypatch, extra_page, pending_count, mcp_clock):
    claude_agent_sdk = pytest.importorskip("claude_agent_sdk")
    entries = (ENTRY,)
    if extra_page:
        entries += (AllowEntry(doc_id="synthetic-policy", page_id="33333333-3333-4333-8333-333333333333", kind="policy"),)
    allow = Allowlist(data_source_id=SOURCE, entries=entries)
    expected_raw = {entry.doc_id: raw(props=PROPS | {"문서 ID": entry.doc_id}) for entry in entries}
    clients = []
    events = []
    extras = ("mcp__notion__notion-update-page", "mcp__notion__future-tool")
    class FakeClient:
        def __init__(self, options):
            self.options = options
            self.status_calls = 0
            self.requests = 0
            clients.append(self)
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            events.append("closed")
        async def get_mcp_status(self):
            self.status_calls += 1
            status = "pending" if self.status_calls <= pending_count else "connected"
            return {"mcpServers": [{"name": "notion", "status": status, "tools": server_tools(*extras)}]}
        async def query(self, prompt):
            assert len(clients) == 2 and events[0] == "closed"
            assert self.status_calls == pending_count + 1
            assert set(extras) <= set(self.options.disallowed_tools)
            assert not {QUERY, FETCH} & set(self.options.disallowed_tools)
            assert BODY not in prompt
            self.requests += 1
            lines = prompt.splitlines()
            if self.requests == 1:
                assert len(lines) == 1
                assert lines[0].startswith(f"1. {QUERY} ")
                assert json.loads(lines[0].split(" ", 2)[2]) == instructed_query_args()
            else:
                assert self.requests == 2 and events[-1] == "query_result_consumed"
                assert len(lines) == len(entries)
                for index, entry in enumerate(entries):
                    assert lines[index].startswith(f"{index + 1}. {FETCH} ")
                    assert json.loads(lines[index].split(" ", 2)[2]) == {"id": entry.page_id}
            for value in (PROPS["판"], PROPS["date:적용일:start"], PROPS["제목"], PROPS["AI 열람"]):
                assert value not in prompt
        async def receive_response(self):
            if self.requests == 1:
                yield init_message(claude_agent_sdk, [QUERY, FETCH, "Read"])
            guard = self.options.hooks["PreToolUse"][0].hooks[0]
            post = self.options.hooks["PostToolUse"][0].hooks[0]
            if self.requests == 1:
                result_rows = []
                for entry in entries:
                    result_rows.extend(json.loads(rows(**{"문서 ID": entry.doc_id, "url": "https://www.notion.so/" + entry.page_id.replace("-", "")}))["results"])
                calls = [(QUERY, instructed_query_args(), json.dumps({"results": result_rows, "has_more": False}))]
            else:
                calls = [(FETCH, {"id": entry.page_id}, expected_raw[entry.doc_id]) for entry in entries]
            for tool, args, response in calls:
                decision = await guard({"tool_name": tool, "tool_input": args})
                assert decision["hookSpecificOutput"]["permissionDecision"] == "allow"
                await post({"tool_name": tool, "tool_input": args, "tool_response": response})
            yield claude_agent_sdk.ResultMessage(subtype="success", duration_ms=0, duration_api_ms=0, is_error=False, num_turns=1, session_id="synthetic")
            if self.requests == 1:
                events.append("query_result_consumed")
    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", FakeClient)
    assert asyncio.run(fetch_pages(allow)) == expected_raw
    assert [client.requests for client in clients] == [0, 2]
    assert len(mcp_clock["sleeps"]) == 2 * pending_count


@pytest.mark.parametrize("br", ["<br>", "<br/>", "<br />"])
def test_break_keeps_table_cells_and_paragraph_lines(br, tmp_path):
    from recon.drafter import row_cells
    body = f"판 v1\n## 4. 체크리스트\n### 준비\n| ID | 항목 |\n| --- | --- |\n| ON-01 | 첫째{br}둘째 |\n문단 첫째{br}둘째\n## 5. 끝\n"
    text = to_knowledge_text(NotionFetch.from_response(raw(body), ENTRY.doc_id), ENTRY)
    out = write_snapshot({ENTRY.doc_id: text}, tmp_path / "snapshot", datetime.now(timezone.utc))
    doc, = load_knowledge(out).docs
    assert row_cells(doc, "ON-01") == {"ID": "ON-01", "항목": "첫째 둘째"}
    assert "문단 첫째\n둘째" in doc.body


@pytest.mark.parametrize("fence", ["```\n## 가짜 끝\nPRIVATE\n```", "```python\n# 가짜 제목\nPRIVATE\n```"])
def test_code_fence_in_selected_body_fails(fence):
    body = BODY.replace("### 준비", fence + "\n### 준비")
    with pytest.raises(NotionReadError) as caught:
        to_knowledge_text(NotionFetch.from_response(raw(body), ENTRY.doc_id), ENTRY)
    assert caught.value.code == "unsupported_block"
    assert "PRIVATE" not in str(caught.value)


def test_code_fence_outside_selected_body_is_ignored():
    body = BODY + "\n```\n# 범위 밖\n```"
    assert to_knowledge_text(NotionFetch.from_response(raw(body), ENTRY.doc_id), ENTRY) == to_knowledge_text(NotionFetch.from_response(raw(), ENTRY.doc_id), ENTRY)


@pytest.mark.parametrize("delimiter", ["<content>", "</content>", "<properties>", "</properties>"])
def test_duplicate_raw_delimiters_fail(delimiter):
    with pytest.raises(NotionReadError, match="invalid_fetch"):
        NotionFetch.from_response(raw(BODY + delimiter + "PRIVATE"), ENTRY.doc_id)


@pytest.mark.parametrize("text", [None, 1, {}, []])
def test_nontext_fetch_payload_is_sanitized(text):
    with pytest.raises(NotionReadError, match="invalid_fetch"):
        NotionFetch.from_response(json.dumps({"text": text}), ENTRY.doc_id)


@pytest.mark.parametrize("identifier", [
    "{" + PAGE + "}", "urn:uuid:" + PAGE, PAGE + "\n",
    "https://www.notion.so/prefix" + PAGE.replace("-", ""),
    "https://www.notion.so/" + PAGE, "https://www.notion.so/" + PAGE.replace("-", "") + "/",
    "https://user" + chr(64) + "www.notion.so/" + PAGE.replace("-", ""),
    "https://www.notion.so:443/" + PAGE.replace("-", ""),
    "https://www.notion.so/" + PAGE.replace("-", "") + "?x=1",
])
def test_fetch_id_rejects_noncanonical_forms(identifier):
    session = ReadSession(ALLOW)
    authorize(session)
    assert pre(session, FETCH, {"id": identifier})["hookSpecificOutput"]["permissionDecision"] == "deny"
    with pytest.raises(NotionReadError, match="^notion: tool_denied:fetch_args$"):
        session.finish()


@pytest.mark.parametrize("identifier", [PAGE, PAGE.replace("-", ""),
    "https://notion.so/" + PAGE.replace("-", ""),
    "https://www.notion.so/slug-" + PAGE.replace("-", ""),
    "https://app.notion.com/p/slug-" + PAGE.replace("-", ""),
])
def test_fetch_id_accepts_only_specified_forms(identifier):
    session = ReadSession(ALLOW)
    authorize(session)
    assert pre(session, FETCH, {"id": identifier})["hookSpecificOutput"]["permissionDecision"] == "allow"


@pytest.mark.parametrize("compact", [False, True])
def test_uppercase_hex_id_is_denied(compact):
    page = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    entry = AllowEntry(doc_id="synthetic-policy", page_id=page, kind="policy")
    session = ReadSession(Allowlist(data_source_id=SOURCE, entries=(entry,)))
    query_row = json.loads(rows())
    query_row["results"][0].update({"문서 ID": entry.doc_id, "url": "https://notion.so/" + page.replace("-", "")})
    capture(session, QUERY, query_args(), json.dumps(query_row))
    identifier = page.replace("-", "") if compact else page
    assert pre(session, FETCH, {"id": identifier})["hookSpecificOutput"]["permissionDecision"] == "allow"
    assert pre(session, FETCH, {"id": identifier.upper()})["hookSpecificOutput"]["permissionDecision"] == "deny"


@pytest.mark.parametrize("method", ["guard_tool", "capture"])
def test_hooks_fail_closed_on_unexpected_exception(monkeypatch, method):
    session = ReadSession(ALLOW)
    def explode(args):
        raise RuntimeError("PRIVATE")
    monkeypatch.setattr(session, "_query", explode)
    if method == "guard_tool":
        assert pre(session, QUERY, query_args())["hookSpecificOutput"]["permissionDecision"] == "deny"
        code = "tool_denied:unexpected"
    else:
        capture(session, QUERY, query_args(), rows())
        code = "invalid_tool_result"
    with pytest.raises(NotionReadError) as caught:
        session.finish()
    assert caught.value.code == code and "PRIVATE" not in str(caught.value)


def test_sdk_descendant_logs_are_suppressed_and_level_restored(caplog):
    import logging
    from recon.notion import _private_sdk_logs
    logger = logging.getLogger("claude_agent_sdk")
    child = logging.getLogger("claude_agent_sdk.new_module.descendant")
    old_level, child_level = logger.level, child.level
    try:
        logger.setLevel(logging.DEBUG)
        child.setLevel(logging.NOTSET)
        caplog.set_level(logging.DEBUG)
        with pytest.raises(RuntimeError):
            with _private_sdk_logs():
                assert logger.level > logging.CRITICAL
                child.critical("PRIVATE")
                raise RuntimeError("synthetic")
        assert logger.level == logging.DEBUG
        assert "PRIVATE" not in caplog.text
    finally:
        logger.setLevel(old_level)
        child.setLevel(child_level)


@pytest.mark.parametrize("change", [
    {"limit": 99}, {"limit": 100.0}, {"limit": None}, {"filter": None},
    {"filter": {"type": "group", "operator": "or", "filters": []}},
])
def test_query_rejects_uninstructed_filter_or_limit(change):
    session = ReadSession(ALLOW)
    args = query_args()
    args["data"].update(change)
    assert pre(session, QUERY, args)["hookSpecificOutput"]["permissionDecision"] == "deny"


@pytest.mark.parametrize("missing", ["filter", "limit"])
def test_query_requires_filter_and_limit(missing):
    args = query_args()
    args["data"].pop(missing)
    assert pre(ReadSession(ALLOW), QUERY, args)["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_missing_sdk_is_sanitized(monkeypatch):
    import builtins
    original_import = builtins.__import__
    def missing_sdk(name, *args, **kwargs):
        if name == "claude_agent_sdk":
            raise ImportError("PRIVATE")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", missing_sdk)
    with pytest.raises(NotionReadError, match="^notion: sdk_missing$"):
        asyncio.run(fetch_pages(ALLOW))


@pytest.mark.parametrize("count", [1, 2, 3])
def test_session_budget_turns_and_hook_bindings(count):
    pytest.importorskip("claude_agent_sdk")
    import recon.notion as notion
    entries = tuple(AllowEntry(doc_id=f"synthetic-{i}", page_id=f"{i:08d}-1111-4111-8111-111111111111", kind="policy") for i in range(count))
    allow = Allowlist(data_source_id=SOURCE, entries=entries)
    session = ReadSession(allow)
    options = build_options(allow, session)
    assert options.max_turns == 2 + 2 * count
    assert options.max_budget_usd == notion.MAX_BUDGET_USD == 0.5
    assert options.hooks["PreToolUse"][0].hooks == [session.guard_tool]
    assert options.hooks["PostToolUse"][0].hooks == [session.capture]


@pytest.mark.parametrize("result_error", [False, True])
def test_hook_error_precedes_result_message(monkeypatch, result_error):
    claude_agent_sdk = pytest.importorskip("claude_agent_sdk")
    class FakeClient:
        def __init__(self, options):
            self.options = options
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def get_mcp_status(self):
            return {"mcpServers": [{"name": "notion", "status": "connected", "tools": server_tools()}]}
        async def query(self, prompt):
            pass
        async def receive_response(self):
            yield init_message(claude_agent_sdk)
            post = self.options.hooks["PostToolUse"][0].hooks[0]
            await post({"tool_name": QUERY, "tool_input": query_args(), "tool_response": rows("읽지 않음")}, "q", {})
            yield claude_agent_sdk.ResultMessage(subtype="error" if result_error else "success", duration_ms=0, duration_api_ms=0, is_error=result_error, num_turns=1, session_id="synthetic")
    monkeypatch.setattr(claude_agent_sdk, "ClaudeSDKClient", FakeClient)
    with pytest.raises(NotionReadError, match="^synthetic-checklist: access_denied$"):
        asyncio.run(fetch_pages(ALLOW))


def test_cli_unexpected_error_is_sanitized(monkeypatch, tmp_path, capsys):
    from scripts import fetch_notion
    def explode(_):
        raise RuntimeError("PRIVATE")
    monkeypatch.setattr(fetch_notion, "load_allowlist", explode)
    out = tmp_path / "snapshot"
    assert fetch_notion.main(["--allowlist", "synthetic", "--out", str(out)]) == 1
    assert not out.exists()
    assert capsys.readouterr().err == "notion: unexpected_error\n"


@pytest.mark.parametrize(("section_level", "child_level", "expected"), [(1, 2, 2), (1, 3, 3), (2, 4, 3), (3, 4, 2), (4, 6, 3)])
def test_headings_promoted_relative_to_section(section_level, child_level, expected):
    body = f"판 v1\n{'#' * section_level} 4. 체크리스트\n{'#' * child_level} 준비\n합성 본문\n"
    text = to_knowledge_text(NotionFetch.from_response(raw(body), ENTRY.doc_id), ENTRY)
    assert text.split("---\n", 2)[2] == "#" * expected + " 준비\n합성 본문\n"


def test_paragraph_closing_adds_line_break():
    body = BODY.replace("### 준비", "<p>첫 문단</p><p>둘째 문단</p>\n### 준비")
    text = to_knowledge_text(NotionFetch.from_response(raw(body), ENTRY.doc_id), ENTRY)
    assert "첫 문단\n둘째 문단\n" in text


def test_snapshot_revalidation_failure_removes_committed_folder(monkeypatch, tmp_path):
    import recon.notion_normalize as normalize
    real_load = normalize.load_knowledge
    out = tmp_path / "snapshot"
    calls = []
    def fail_after_rename(path):
        calls.append(path)
        if path == out:
            raise ValueError("PRIVATE")
        return real_load(path)
    monkeypatch.setattr(normalize, "load_knowledge", fail_after_rename)
    text = to_knowledge_text(NotionFetch.from_response(raw(), ENTRY.doc_id), ENTRY)
    with pytest.raises(NotionReadError, match="snapshot_failed"):
        write_snapshot({ENTRY.doc_id: text}, out, datetime.now(timezone.utc))
    assert len(calls) == 2
    assert not out.exists() and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("boundary", ["allowlist", "snapshot"])
@pytest.mark.parametrize("location", ["absolute", "traversal", "sibling-prefix", "root"])
def test_notion_paths_reject_outside_root(monkeypatch, tmp_path, boundary, location):
    import recon.notion_normalize as normalize
    root = tmp_path / "out"
    monkeypatch.setattr(normalize, "OUT_ROOT", root)
    candidates = {
        "absolute": tmp_path / "outside",
        "traversal": root / ".." / "outside",
        "sibling-prefix": tmp_path / "out-other" / "outside",
        "root": root,
    }
    path = candidates[location]
    with pytest.raises(NotionReadError, match="^notion: invalid_path$"):
        if boundary == "allowlist":
            load_allowlist(path)
        else:
            text = to_knowledge_text(NotionFetch.from_response(raw(), ENTRY.doc_id), ENTRY)
            write_snapshot({ENTRY.doc_id: text}, path, datetime.now(timezone.utc))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("boundary", ["allowlist", "snapshot"])
@pytest.mark.parametrize("target_inside", [False, True])
def test_notion_paths_reject_symlink_parents(monkeypatch, tmp_path, boundary, target_inside):
    import recon.notion_normalize as normalize
    root = tmp_path / "out"
    root.mkdir()
    monkeypatch.setattr(normalize, "OUT_ROOT", root)
    target = (root if target_inside else tmp_path) / "target"
    target.mkdir()
    link = root / "link"
    _symlink_or_skip(link, target, target_is_directory=True)
    with pytest.raises(NotionReadError, match="^notion: invalid_path$"):
        if boundary == "allowlist":
            load_allowlist(link / "allow.yaml")
        else:
            text = to_knowledge_text(NotionFetch.from_response(raw(), ENTRY.doc_id), ENTRY)
            write_snapshot({ENTRY.doc_id: text}, link / "snapshot", datetime.now(timezone.utc))
    assert list(target.iterdir()) == []


def test_allowlist_rejects_symlink_file(monkeypatch, tmp_path):
    import recon.notion_normalize as normalize
    monkeypatch.setattr(normalize, "OUT_ROOT", tmp_path)
    target = tmp_path / "target.yaml"
    target.write_text("PRIVATE", encoding="utf-8")
    link = tmp_path / "allow.yaml"
    _symlink_or_skip(link, target)
    with pytest.raises(NotionReadError, match="^notion: invalid_path$"):
        load_allowlist(link)
    assert target.read_text(encoding="utf-8") == "PRIVATE"


@pytest.mark.parametrize("boundary", ["allowlist", "snapshot"])
def test_notion_paths_reject_symlink_root(monkeypatch, tmp_path, boundary):
    import recon.notion_normalize as normalize
    target = tmp_path / "actual"
    target.mkdir()
    root = tmp_path / "out"
    _symlink_or_skip(root, target, target_is_directory=True)
    monkeypatch.setattr(normalize, "OUT_ROOT", root)
    with pytest.raises(NotionReadError, match="^notion: invalid_path$"):
        if boundary == "allowlist":
            load_allowlist(root / "allow.yaml")
        else:
            text = to_knowledge_text(NotionFetch.from_response(raw(), ENTRY.doc_id), ENTRY)
            write_snapshot({ENTRY.doc_id: text}, root / "snapshot", datetime.now(timezone.utc))
    assert list(target.iterdir()) == []


def test_allowed_relative_path_is_resolved(monkeypatch, tmp_path):
    import recon.notion_normalize as normalize
    root = tmp_path / "out"
    root.mkdir()
    monkeypatch.setattr(normalize, "OUT_ROOT", root)
    monkeypatch.chdir(tmp_path)
    from pathlib import Path
    path = Path("out/allow.yaml")
    path.write_text(f"data_source_id: {SOURCE}\nentries:\n  - doc_id: synthetic-checklist\n    page_id: {PAGE}\n    kind: template\n    section: 4. 체크리스트\n", encoding="utf-8")
    assert load_allowlist(path) == ALLOW
    text = to_knowledge_text(NotionFetch.from_response(raw(), ENTRY.doc_id), ENTRY)
    snapshot = write_snapshot({ENTRY.doc_id: text}, Path("out/snapshot"), datetime.now(timezone.utc))
    assert snapshot == root / "snapshot" and snapshot.is_absolute()
    assert len(load_knowledge(snapshot).docs) == 1


def test_tag_extraction_preserves_content_whitespace():
    body = "\n\n  合成 body\n\t\n"
    payload = "<properties>\n " + json.dumps(PROPS) + " \n</properties><content>\n" + body + "</content>"
    fetch = NotionFetch.from_response(json.dumps({"text": payload}), ENTRY.doc_id)
    assert fetch.content == body
    assert fetch.properties.doc_id == ENTRY.doc_id


@pytest.mark.parametrize("suffix", ["  ", "\t  ", "\r"])
def test_section_and_child_headings_with_trailing_whitespace(suffix):
    body = BODY.replace("## 4. 체크리스트", "## 4. 체크리스트" + suffix).replace("### 준비", "### 준비" + suffix)
    text = to_knowledge_text(NotionFetch.from_response(raw(body), ENTRY.doc_id), ENTRY)
    assert text.split("---\n", 2)[2].startswith("## 준비" + suffix + "\n")


@pytest.mark.parametrize("advertised", [[], [{"name": "notion-fetch"}], [{"name": "notion-query-data-sources"}], None])
def test_missing_server_read_tools_stop_before_request(monkeypatch, synthetic_sdk, advertised):
    class FakeClient:
        def __init__(self, options):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def get_mcp_status(self):
            return {"mcpServers": [{"name": "notion", "status": "connected", "tools": advertised}]}
        async def query(self, prompt):
            pytest.fail("invalid inventory must not receive a request")
    monkeypatch.setattr(synthetic_sdk, "ClaudeSDKClient", FakeClient)
    with pytest.raises(NotionReadError, match="^notion: tool_exposure$"):
        asyncio.run(fetch_pages(ALLOW))


@pytest.mark.parametrize("exposed", [[], [QUERY], [FETCH], [QUERY, FETCH, "mcp__notion__notion-update-page"], [QUERY, FETCH, "mcp__other__read"], None])
def test_invalid_init_never_executes_query_or_writes_snapshot(monkeypatch, tmp_path, synthetic_sdk, exposed, capsys):
    from scripts import fetch_notion
    requests = []
    class FakeClient:
        def __init__(self, options):
            self.options = options
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def get_mcp_status(self):
            return {"mcpServers": [{"name": "notion", "status": "connected", "tools": server_tools()}]}
        async def query(self, prompt):
            requests.append(prompt)
        async def receive_response(self):
            yield synthetic_sdk.SystemMessage(subtype="init", data={"tools": exposed})
            pytest.fail("invalid init must stop before query tool execution")
    monkeypatch.setattr(synthetic_sdk, "ClaudeSDKClient", FakeClient)
    monkeypatch.setattr(fetch_notion, "load_allowlist", lambda _: ALLOW)
    out = tmp_path / "snapshot"
    assert fetch_notion.main(["--allowlist", "synthetic", "--out", str(out)]) == 1
    assert len(requests) == 1 and FETCH not in requests[0]
    assert not out.exists()
    assert capsys.readouterr().err == "notion: tool_exposure\n"


@pytest.mark.parametrize(("response", "code"), [
    (rows("읽지 않음"), "access_denied"),
    (rows(**{"담당자": "PRIVATE"}), "person_property_present"),
    (rows(**{"작성자": None}), "unknown_property"),
    (json.dumps({"results": [], "has_more": False}), "invalid_tool_result"),
    (None, "missing_document"),
])
def test_invalid_query_never_sends_fetch_request(monkeypatch, synthetic_sdk, response, code):
    requests = []
    class FakeClient:
        def __init__(self, options):
            self.options = options
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def get_mcp_status(self):
            return {"mcpServers": [{"name": "notion", "status": "connected", "tools": server_tools()}]}
        async def query(self, prompt):
            requests.append(prompt)
            assert len(requests) == 1 and FETCH not in prompt
        async def receive_response(self):
            yield init_message(synthetic_sdk)
            if response is not None:
                post = self.options.hooks["PostToolUse"][0].hooks[0]
                await post({"tool_name": QUERY, "tool_input": query_args(), "tool_response": response})
            yield synthetic_sdk.ResultMessage(is_error=False)
    monkeypatch.setattr(synthetic_sdk, "ClaudeSDKClient", FakeClient)
    with pytest.raises(NotionReadError) as caught:
        asyncio.run(fetch_pages(ALLOW))
    assert caught.value.code == code and len(requests) == 1


def test_missing_init_denies_query_tool(monkeypatch, synthetic_sdk):
    class FakeClient:
        def __init__(self, options):
            self.options = options
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def get_mcp_status(self):
            return {"mcpServers": [{"name": "notion", "status": "connected", "tools": server_tools()}]}
        async def query(self, prompt):
            pass
        async def receive_response(self):
            guard = self.options.hooks["PreToolUse"][0].hooks[0]
            decision = await guard({"tool_name": QUERY, "tool_input": query_args()})
            assert decision["hookSpecificOutput"]["permissionDecision"] == "deny"
            yield synthetic_sdk.ResultMessage(is_error=False)
    monkeypatch.setattr(synthetic_sdk, "ClaudeSDKClient", FakeClient)
    with pytest.raises(NotionReadError, match="^notion: tool_exposure_unverified$"):
        asyncio.run(fetch_pages(ALLOW))


def test_query_result_required_even_after_valid_rows(monkeypatch, synthetic_sdk):
    requests = []
    class FakeClient:
        def __init__(self, options):
            self.options = options
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def get_mcp_status(self):
            return {"mcpServers": [{"name": "notion", "status": "connected", "tools": server_tools()}]}
        async def query(self, prompt):
            requests.append(prompt)
        async def receive_response(self):
            yield init_message(synthetic_sdk)
            post = self.options.hooks["PostToolUse"][0].hooks[0]
            await post({"tool_name": QUERY, "tool_input": query_args(), "tool_response": rows()})
            guard = self.options.hooks["PreToolUse"][0].hooks[0]
            decision = await guard({"tool_name": FETCH, "tool_input": {"id": PAGE}})
            assert decision["hookSpecificOutput"]["permissionDecision"] == "deny"
            yield synthetic_sdk.ResultMessage(is_error=False)
    monkeypatch.setattr(synthetic_sdk, "ClaudeSDKClient", FakeClient)
    with pytest.raises(NotionReadError, match="^notion: tool_denied:fetch_before_query$"):
        asyncio.run(fetch_pages(ALLOW))
    assert len(requests) == 1


@pytest.mark.parametrize("require_tool_exposure", [False, True])
def test_query_after_completed_is_denied_without_overwriting_rows(require_tool_exposure):
    session = ReadSession(ALLOW, require_tool_exposure=require_tool_exposure)
    session.tool_exposure_verified = True
    assert pre(session, QUERY, query_args())["hookSpecificOutput"]["permissionDecision"] == "allow"
    capture(session, QUERY, query_args(), rows())
    original_rows = dict(session.rows)
    session.query_completed = True
    assert pre(session, QUERY, query_args())["hookSpecificOutput"]["permissionDecision"] == "deny"
    capture(session, QUERY, query_args(), rows(판="PRIVATE"))
    assert session.rows == original_rows
    assert str(session.error) == "notion: tool_denied:query_after_completed"
    with pytest.raises(NotionReadError, match="^notion: tool_denied:query_after_completed$"):
        session.finish()


@pytest.mark.parametrize("tool", [QUERY, FETCH])
def test_unverified_exposure_reason_is_preserved(tool):
    session = ReadSession(ALLOW, require_tool_exposure=True)
    args = query_args() if tool == QUERY else {"id": PAGE}
    assert pre(session, tool, args)["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert str(session.error) == "notion: tool_exposure_unverified"
    first_error = session.error
    assert pre(session, "PRIVATE", {})["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert session.error is first_error


@pytest.mark.parametrize("changed", [False, True])
def test_second_request_init_revalidated(monkeypatch, tmp_path, synthetic_sdk, capsys, changed):
    from scripts import fetch_notion
    requests, fetch_calls = [], []
    class FakeClient:
        def __init__(self, options):
            self.options = options
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def get_mcp_status(self):
            return {"mcpServers": [{"name": "notion", "status": "connected", "tools": server_tools()}]}
        async def query(self, prompt):
            requests.append(prompt)
        async def receive_response(self):
            second = len(requests) == 2
            tools = [QUERY, FETCH, "mcp__notion__unexpected"] if changed and second else [QUERY, FETCH]
            yield init_message(synthetic_sdk, tools)
            guard = self.options.hooks["PreToolUse"][0].hooks[0]
            post = self.options.hooks["PostToolUse"][0].hooks[0]
            tool, args, response = (FETCH, {"id": PAGE}, raw()) if second else (QUERY, query_args(), rows())
            decision = await guard({"tool_name": tool, "tool_input": args})
            assert decision["hookSpecificOutput"]["permissionDecision"] == "allow"
            if second:
                fetch_calls.append(PAGE)
            await post({"tool_name": tool, "tool_input": args, "tool_response": response})
            yield synthetic_sdk.ResultMessage(is_error=False)
    monkeypatch.setattr(synthetic_sdk, "ClaudeSDKClient", FakeClient)
    monkeypatch.setattr(fetch_notion, "load_allowlist", lambda _: ALLOW)
    out = tmp_path / "snapshot"
    assert fetch_notion.main(["--allowlist", "synthetic", "--out", str(out)]) == int(changed)
    assert len(requests) == 2
    output = capsys.readouterr()
    if changed:
        assert not out.exists() and fetch_calls == []
        assert output.err == "notion: tool_exposure\n" and output.out == ""
    else:
        assert len(load_knowledge(out).docs) == 1 and fetch_calls == [PAGE]
        assert output.out == "documents: 1\n" and output.err == ""


def test_real_sdk_options_only(monkeypatch):
    # synthetic_sdk fixture는 이 테스트를 제외한다. 옵션 생성만 하고 실행은 막는다.
    sdk = pytest.importorskip("claude_agent_sdk")
    def blocked_client(*args, **kwargs):
        pytest.fail("actual SDK execution is forbidden")
    monkeypatch.setattr(sdk, "ClaudeSDKClient", blocked_client)
    disallowed = ("mcp__notion__notion-update-page", "mcp__notion__synthetic-future-tool")
    options = build_options(ALLOW, ReadSession(ALLOW), disallowed=disallowed)
    assert isinstance(options, sdk.ClaudeAgentOptions)
    assert set(disallowed) <= set(options.disallowed_tools)
    assert not {QUERY, FETCH} & set(options.disallowed_tools)


@pytest.mark.parametrize('invalid_id', ['ON-00', 'ON-057', 'ON-10000'])
def test_review_v12_invalid_on_table_row_fails_closed(invalid_id):
    body = f"판 v1\n## 4. 체크리스트\n### 준비\n| ID | 항목 |\n| --- | --- |\n| {invalid_id} | 합성 |\n## 5. 끝\n"
    with pytest.raises(NotionReadError) as caught:
        to_knowledge_text(NotionFetch.from_response(raw(body), ENTRY.doc_id), ENTRY)
    assert caught.value.code == 'invalid_knowledge'
