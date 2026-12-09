"""E10-01 AC-10: no SDK sessions without explicit context exception."""
import ast
import asyncio
from pathlib import Path
from unittest.mock import Mock

import pytest

from recon.access import require_mcp_context_exception


@pytest.mark.parametrize("value", [None, "", "true", "ACCEPTED"])
def test_exception_is_explicit(monkeypatch, value):
    monkeypatch.delenv("RECON_MCP_CONTEXT_EXCEPTION", raising=False)
    if value is not None:
        monkeypatch.setenv("RECON_MCP_CONTEXT_EXCEPTION", value)
    with pytest.raises(RuntimeError, match="^mcp_context_exception_not_accepted$"):
        require_mcp_context_exception()
    monkeypatch.setenv("RECON_MCP_CONTEXT_EXCEPTION", "accepted")
    require_mcp_context_exception()


@pytest.mark.parametrize("entry", ["fetch", "security", "parity", "session", "options", "tools", "internal_fetch"])
def test_sdk_paths_reject_before_any_session(monkeypatch, entry):
    import sys
    from recon import notion
    from eval import kms_security_page, notion_status_parity
    monkeypatch.delenv("RECON_MCP_CONTEXT_EXCEPTION", raising=False)
    sdk = Mock()
    sdk.ClaudeSDKClient.side_effect = AssertionError("SDK constructed")
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", sdk)
    call = {"fetch": notion.fetch_pages, "security": kms_security_page.probe_live,
            "parity": notion_status_parity.probe_live, "session": notion.ReadSession,
            "options": notion.build_options, "tools": notion._list_server_tools,
            "internal_fetch": notion._fetch_pages}[entry]
    with pytest.raises(RuntimeError, match="^mcp_context_exception_not_accepted$"):
        result = call(None)
        if entry not in {"session", "options"}:
            asyncio.run(result)
    sdk.ClaudeSDKClient.assert_not_called()


def test_product_runtime_has_no_mcp_session_imports():
    root = Path(__file__).resolve().parents[1] / "src" / "recon"
    for name in ("pipeline", "api", "api_engine", "freshness", "notion_live"):
        tree = ast.parse((root / f"{name}.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name not in {"recon.notion", "claude_agent_sdk"} for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert node.module not in {"recon.notion", "claude_agent_sdk"}
                assert not (node.module == "recon" and any(a.name == "notion" for a in node.names))
