from contextlib import nullcontext

import pytest

from scripts import workflow_run_abandon as command


ARGS = ["--run-id", "run-" + "a" * 32, "--approved-by", "fixture-approver",
        "--reason", "checkpoint_invalid", "--refusal-id", "42"]


@pytest.mark.parametrize("args", [ARGS[:2] + ARGS[4:], ARGS[:5] + ["operations_halted"] + ARGS[6:]])
def test_abandon_requires_approval_and_permanent_reason(args, monkeypatch):
    monkeypatch.setattr(command, "connect_psycopg", lambda *args, **kwargs: pytest.fail("connected"))
    with pytest.raises(SystemExit) as error:
        command.main(args)
    assert error.value.code == 2


def test_abandon_command_uses_migration_environment_and_settings(monkeypatch):
    calls = []
    settings, conn = object(), object()

    def connect(current, *, autocommit):
        assert current is settings and autocommit is True
        calls.append("connect")
        return nullcontext(conn)

    monkeypatch.setattr(command, "assert_migration_environment", lambda _: calls.append("guard"))
    monkeypatch.setattr(command, "load_migration_settings", lambda: settings)
    monkeypatch.setattr(command, "connect_psycopg", connect)
    monkeypatch.setattr(command, "open_checkpointer", lambda current: calls.append(current))
    monkeypatch.setattr(command, "abandon_run", lambda *args: calls.append(args))
    assert command.main(ARGS) == 0
    assert calls == ["guard", "connect", conn, (conn, ARGS[1], 42, ARGS[3], ARGS[5])]


@pytest.mark.parametrize("value", ["0", "-1", "abc"])
def test_abandon_requires_positive_refusal_id(value):
    with pytest.raises(SystemExit) as error:
        command.main(ARGS[:-1] + [value])
    assert error.value.code == 2
