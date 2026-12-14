import pytest

from scripts import workflow_checkpoint_purge as command


def test_requires_approving_actor(monkeypatch):
    monkeypatch.setattr(command, "connect_psycopg", lambda *args, **kwargs: pytest.fail("connected"))
    with pytest.raises(SystemExit) as result:
        command.main(["--run-id", "run-" + "0" * 32])
    assert result.value.code == 2
