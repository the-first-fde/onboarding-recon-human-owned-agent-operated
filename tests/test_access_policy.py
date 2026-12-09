"""E10-01 AC-01..03: synthetic source policy, no data pack required."""
from datetime import datetime
from pathlib import Path

import pytest

from recon.access import AccessPolicy, AccessPolicyError, load_access_policy
from recon.collectors import MockCollector, is_collectable
from recon.models import Event


def policy_file(tmp_path, content):
    path = tmp_path / "sources.yaml"
    path.write_text(content, encoding="utf-8", newline="\n")
    return path


def test_explicit_channel_kind_allowlist(tmp_path):
    policy = load_access_policy(policy_file(tmp_path, "sources:\n  chat: [space_post]\n"))
    event = Event(ts=datetime(2026, 9, 1), channel="chat", kind="space_post", ref="fake")
    assert is_collectable(event, policy)
    assert not is_collectable(event.model_copy(update={"kind": "space_reply"}), policy)
    assert not is_collectable(event.model_copy(update={"kind": "dm"}), AccessPolicy(frozenset({("chat", "dm")})))
    assert not is_collectable(event.model_copy(update={"kind": "future_kind"}), policy)


@pytest.mark.parametrize("content,code", [
    ("sources:\n  chat: [dm]\n", "dm_not_allowed"),
    ("sources:\n  chat: [invented]\n", "unknown_kind"),
    ("sources:\n  invented: [sent]\n", "unknown_kind"),
    ("sources: []", "access_policy_unavailable"),
    ("sources:\n  chat: space_post", "access_policy_unavailable"),
    ("[", "access_policy_unavailable"),
    ("", "access_policy_unavailable"),
    ("sources: {}\nextra: true", "access_policy_unavailable"),
])
def test_invalid_policy(tmp_path, content, code):
    with pytest.raises(AccessPolicyError, match=f"^{code}$"):
        load_access_policy(policy_file(tmp_path, content))


def test_missing_unreadable_policy_precedes_collection(tmp_path, monkeypatch):
    with pytest.raises(AccessPolicyError, match="^access_policy_unavailable$"):
        MockCollector(tmp_path, policy_path=tmp_path / "missing")
    def denied(*args, **kwargs):
        raise PermissionError("synthetic private error")
    monkeypatch.setattr(Path, "read_text", denied)
    with pytest.raises(AccessPolicyError, match="^access_policy_unavailable$") as error:
        load_access_policy(tmp_path / "denied")
    assert error.value.__suppress_context__


def test_empty_policy_is_unavailable(tmp_path):
    with pytest.raises(AccessPolicyError, match="^access_policy_unavailable$"):
        load_access_policy(policy_file(tmp_path, "sources: {}"))


def test_default_policy_preserves_existing_kinds():
    from recon.models import KINDS
    assert load_access_policy().allowed == frozenset(
        (channel, kind) for channel, kinds in KINDS.items() for kind in kinds
        if (channel, kind) != ("chat", "dm"))


def test_r1_policy_is_cached_and_resettable(monkeypatch):
    """실행마다 한 번 로드해 주입하거나 캐시한다. 이벤트마다 디스크를 읽지 않는다 (테스트용 캐시 초기화 수단 포함)."""
    import recon.access as access
    reset = getattr(access, "clear_access_policy_cache", lambda: None)
    reset()
    original = Path.read_text
    reads = []
    def read(path, *args, **kwargs):
        if path.name == "sources.yaml":
            reads.append(path)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", read)
    event = Event(ts=datetime(2026, 9, 1), channel="chat", kind="space_post", ref="fake")
    try:
        for _ in range(20):
            assert is_collectable(event)
        assert len(reads) == 1
        reset()
        assert is_collectable(event)
        assert len(reads) == 2
    finally:
        reset()


@pytest.mark.parametrize("content", ["sources: {}", "sources:\n  chat: []", "sources:\n  chat: [dm]\n  chat: [space_post]", "sources: {}\nsources: {chat: [space_post]}"])
def test_r6_empty_or_duplicate_policy_rejected(tmp_path, content):
    """빈 허용 목록 · 중복 YAML 키는 access_policy_unavailable 로 거부한다."""
    with pytest.raises(AccessPolicyError, match="^access_policy_unavailable$"):
        load_access_policy(policy_file(tmp_path, content))


def test_r7_linked_parent_is_allowed_but_file_is_rejected(tmp_path, monkeypatch):
    """정책 파일 자체가 링크 · junction 이면 거부하고, 상위 경로 전체 검사는 없앤다 (정상 환경의 링크된 홈 · 임시 폴더에서 멈추지 않게)."""
    path = policy_file(tmp_path, "sources: {chat: [space_post]}")
    monkeypatch.setattr(Path, "is_symlink", lambda p: p == tmp_path)
    assert load_access_policy(path).allowed == frozenset({("chat", "space_post")})
    monkeypatch.setattr(Path, "is_symlink", lambda p: p == path)
    with pytest.raises(AccessPolicyError, match="^access_policy_unavailable$"):
        load_access_policy(path)
    monkeypatch.setattr(Path, "is_symlink", lambda p: False)
    monkeypatch.setattr(Path, "is_junction", lambda p: p == path, raising=False)
    with pytest.raises(AccessPolicyError, match="^access_policy_unavailable$"):
        load_access_policy(path)
