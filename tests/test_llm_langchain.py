"""Synthetic responses only; network and tracing must stay disabled."""
from collection_helpers import synthetic_cutoff
import logging
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from recon.llm_langchain import LangChainDraftClient
from recon.drafter import DRAFT_MAX_TOKENS, _STOP_REASONS


pytestmark = pytest.mark.usefixtures("no_external_network")


@pytest.fixture(autouse=True)
def optional_runtime(request):
    if request.node.name != "test_lazy_import":
        pytest.importorskip("langchain_core")
        pytest.importorskip("langsmith")


@pytest.mark.parametrize("content,expected", [
    ("한글\n", "한글\n"),
    ([{"type": "text", "text": "첫"}, {"type": "thinking", "thinking": "hidden"},
      {"type": "text", "text": "둘"}], "첫둘"), ([], ""),
])
@pytest.mark.parametrize("reason", [*_STOP_REASONS, "PRIVATE REASON", None])
def test_contract(content, expected, reason, monkeypatch, caplog):
    from langsmith.run_helpers import get_tracing_context
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-key")
    monkeypatch.setenv("RECON_DRAFT_MODEL", "synthetic-model")
    options = []

    class Chat:
        def _generate(self, messages, **kwargs):
            assert get_tracing_context()["enabled"] is False
            assert [(m.type, m.content) for m in messages] == [("system", "system"), ("human", "user")]
            assert kwargs == {"stop": None, "run_manager": None}
            return SimpleNamespace(generations=[SimpleNamespace(message=SimpleNamespace(
                content=content, response_metadata={"stop_reason": reason}))])

    def factory(**kwargs):
        assert get_tracing_context()["enabled"] is False
        options.append(kwargs)
        return Chat()

    with caplog.at_level(logging.INFO):
        client = LangChainDraftClient(chat_factory=factory)
        assert client.complete("system", "user") == expected
    assert options == [dict(model="synthetic-model", max_tokens=DRAFT_MAX_TOKENS,
                            max_retries=0, api_key="synthetic-key", cache=False,
                            anthropic_api_url="https://api.anthropic.com", timeout=-1)]
    assert f"draft_stop_{reason if reason in _STOP_REASONS else 'other'}" in caplog.text
    assert "PRIVATE REASON" not in caplog.text
    assert "synthetic-key" not in caplog.text


def test_exception_propagates_and_context_restored():
    from langsmith import tracing_context
    from langsmith.run_helpers import get_tracing_context
    error = RuntimeError("synthetic private error")

    def factory(**kwargs):
        raise error

    with tracing_context(enabled=True):
        with pytest.raises(RuntimeError) as caught:
            LangChainDraftClient(chat_factory=factory).complete("s", "u")
        assert caught.value is error
        assert get_tracing_context()["enabled"] is True


def test_lazy_import():
    code = '''
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.startswith(("langchain", "langsmith", "anthropic")):
        raise ImportError("optional dependency absent")
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
import recon.drafter
from recon.llm_langchain import LangChainDraftClient
client = LangChainDraftClient()
try:
    client.complete("s", "u")
except ImportError:
    pass
else:
    raise AssertionError("expected lazy optional import")
'''
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-c", code], cwd=root,
                            env=os.environ | {"PYTHONPATH": str(root / "src")},
                            capture_output=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr


def test_default_factory_is_lazy_and_uses_same_options(monkeypatch):
    langchain_anthropic = pytest.importorskip("langchain_anthropic")
    calls = []
    class Chat:
        def __init__(self, **options):
            calls.append(options)
        def _generate(self, messages, **kwargs):
            return SimpleNamespace(generations=[SimpleNamespace(message=SimpleNamespace(
                content="fixed", response_metadata={}))])
    monkeypatch.setattr(langchain_anthropic, "ChatAnthropic", Chat)
    client = LangChainDraftClient(model="synthetic")
    assert calls == []
    assert client.complete("s", "u") == "fixed"
    assert calls[0]["model"] == "synthetic"
    assert "temperature" not in calls[0]


def test_global_hooks_debug_tracing_and_cache_are_bypassed(monkeypatch, capsys, caplog):
    from contextvars import ContextVar
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.caches import InMemoryCache
    from langchain_core.globals import (get_debug, get_verbose, get_llm_cache,
                                       set_debug, set_verbose, set_llm_cache)
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.tracers import context
    received, provider_calls, models = [], [], []

    class Receiver(BaseCallbackHandler):
        def on_chat_model_start(self, serialized, messages, **kwargs):
            received.append(messages)

    class FixedChat(BaseChatModel):
        @property
        def _llm_type(self):
            return "synthetic-fixed"
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            assert stop is None and run_manager is None
            provider_calls.append(1)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="fixed"))])

    def factory(**options):
        model = FixedChat(cache=options.get("cache"))
        models.append(model)
        return model

    hook = ContextVar("synthetic_receiver", default=Receiver())
    monkeypatch.setattr(context, "_configure_hooks", list(context._configure_hooks))
    context.register_configure_hook(hook, inheritable=True)
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.setenv(name, "true")
    cache = InMemoryCache()
    previous = get_debug(), get_verbose(), get_llm_cache()
    try:
        set_debug(True)
        set_verbose(True)
        set_llm_cache(cache)
        client = LangChainDraftClient(chat_factory=factory)
        assert client.complete("PRIVATE SYSTEM SENTINEL", "PRIVATE USER SENTINEL") == "fixed"
        assert client.complete("PRIVATE SYSTEM SENTINEL", "PRIVATE USER SENTINEL") == "fixed"
    finally:
        set_debug(previous[0])
        set_verbose(previous[1])
        set_llm_cache(previous[2])
    assert received == []
    assert len(provider_calls) == 2
    assert all(model.cache is False for model in models)
    assert cache._cache == {}
    output = capsys.readouterr()
    for sentinel in ("PRIVATE SYSTEM SENTINEL", "PRIVATE USER SENTINEL"):
        assert sentinel not in output.out + output.err + caplog.text


@pytest.mark.parametrize("base", [None, "https://synthetic.invalid/anthropic"])
@pytest.mark.parametrize("api_url", [None, "https://ignored.invalid"])
def test_real_model_address_timeout_and_stop_metadata(base, api_url, monkeypatch, caplog):
    module = pytest.importorskip("langchain_anthropic")
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx2")
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    monkeypatch.setenv("LANGSMITH_GATEWAY_API_KEY", "synthetic-gateway-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-provider-key")
    monkeypatch.delenv("ANTHROPIC_API_URL", raising=False)
    if api_url:
        monkeypatch.setenv("ANTHROPIC_API_URL", api_url)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    if base:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", base)
    expected = base or "https://api.anthropic.com"
    clients, models = [], []

    def transport(request):
        assert str(request.url).startswith(expected)
        assert request.headers["authorization"] == "Bearer synthetic-provider-key"
        return httpx.Response(200, json={"id": "synthetic", "type": "message", "role": "assistant",
            "model": "synthetic", "content": [{"type": "text", "text": "fixed"}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1}})

    def factory(**options):
        http = anthropic.DefaultHttpxClient(transport=httpx.MockTransport(transport))
        clients.append(http)
        model = module.ChatAnthropic(**options, http_client=http)
        models.append(model)
        return model

    try:
        with caplog.at_level(logging.INFO):
            assert LangChainDraftClient(chat_factory=factory).complete("s", "u") == "fixed"
        model = models[0]
        assert model.anthropic_api_url == expected
        assert not model._uses_gateway
        assert str(model._client.base_url).rstrip("/") == expected
        assert model.cache is False
        assert model._client.timeout == anthropic.DEFAULT_TIMEOUT
        assert model._client._client.timeout == anthropic.DEFAULT_TIMEOUT
        assert model._client.max_retries == 0
        assert "draft_stop_end_turn" in caplog.text
    finally:
        for http in clients:
            http.close()


@pytest.mark.parametrize("status,error_type", [(400, "BadRequestError"), (401, "AuthenticationError"),
                                             (429, "RateLimitError"), (500, "InternalServerError")])
def test_real_transport_exception_types_and_drafter_semantics(status, error_type, monkeypatch, caplog):
    module = pytest.importorskip("langchain_anthropic")
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx2")
    from datetime import date
    from recon.drafter import AnthropicDraftClient, Drafter
    from recon.knowledge import KnowledgeDoc
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-key")
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    clients, calls = [], []
    original = anthropic.Anthropic

    def transport(request):
        calls.append(1)
        return httpx.Response(status, json={"type": "error", "error": {
            "type": "invalid_request_error", "message": "PRIVATE TRANSPORT SENTINEL"}})

    def http_client():
        client = anthropic.DefaultHttpxClient(transport=httpx.MockTransport(transport))
        clients.append(client)
        return client

    def sdk_factory(**options):
        return original(**options, http_client=http_client())

    def chat_factory(**options):
        return module.ChatAnthropic(**options, http_client=http_client())

    monkeypatch.setattr(anthropic, "Anthropic", sdk_factory)
    template = KnowledgeDoc(observed_at="2000-01-01T00:00:00+09:00", id="onboarding-checklist", kind="template", title="Synthetic",
        source="synthetic", version="v1", effective_from=date(2026, 1, 1), item_ids=("ON-01",),
        access_scope="llm_allowed", path=Path("synthetic.md"),
        body="## Synthetic\n| ID | 항목 |\n| --- | --- |\n| ON-01 | Setup |\n", observed_basis='manifest', observed_precision='second', observed_kind='observed')
    source = template.model_copy(update={"id": "sample-policy", "kind": "policy",
                                        "body": "Synthetic policy.", "item_ids": ()})
    pair = [AnthropicDraftClient(model="synthetic"),
            LangChainDraftClient(model="synthetic", chat_factory=chat_factory)]
    try:
        types = []
        for client in pair:
            with pytest.raises(anthropic.APIError) as caught:
                client.complete("s", "u")
            types.append(type(caught.value).__name__)
        assert types[0] == error_type
        assert types[1] != types[0]
        calls.clear()
        outcomes, failures = [], []
        for client in pair:
            drafter = Drafter(client)
            outcomes.append(drafter.draft(source, template, as_of=synthetic_cutoff(date(2026,11,23))))
            failures.append(drafter.failures)
        assert outcomes[0] == outcomes[1]
        assert outcomes[0].drafts == () and outcomes[0].attempts == 2
        assert failures == [1, 1]
        assert len(calls) == 4
        for name in types:
            assert f"exception={name}" in caplog.text
        assert "PRIVATE TRANSPORT SENTINEL" not in caplog.text
    finally:
        for client in clients:
            client.close()
