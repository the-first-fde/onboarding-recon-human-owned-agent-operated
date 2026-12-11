"""Database-free checks of the KMS Alembic revision."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip('alembic')
from recon.item_ids import ITEM_ID_PATTERN

REVISION = Path(__file__).resolve().parents[1] / 'migrations' / 'versions' / '0001_kms_schema.py'


def load_revision():
    spec = importlib.util.spec_from_file_location('kms_revision', REVISION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_revision_uses_shared_item_id_pattern():
    revision = load_revision()
    assert revision.ITEM_ID_PATTERN == ITEM_ID_PATTERN
    assert ITEM_ID_PATTERN in revision.ITEM_ID_CHECK
    assert revision.revision == '0001_kms_schema'
    assert revision.down_revision is None


def test_y1_syncing_is_a_valid_access_sync_status(monkeypatch):
    revision = load_revision()
    statements = []
    monkeypatch.setattr(revision.op, 'execute', lambda sql: statements.append(str(sql)))
    revision.upgrade()
    state = next(sql for sql in statements if 'CREATE TABLE recon.access_sync_state' in sql)
    assert "'verified','syncing','failed'" in state


def test_upgrade_emits_schema_objects_and_downgrade_drops_them(monkeypatch):
    revision = load_revision()
    commands = []
    monkeypatch.setattr(revision.op, 'execute', lambda statement: commands.append(str(statement)))
    revision.upgrade()
    sql = '\n'.join(commands).lower()
    for name in ('index_version', 'knowledge_doc', 'knowledge_doc_item', 'index_version_doc',
                 'access_current', 'doc_relation', 'knowledge_history', 'access_sync_state'):
        assert 'create table recon.' + name in sql
    assert 'generated always as identity' in sql
    assert 'generated always as' in sql and 'item_no' in sql
    assert 'before truncate' in sql and 'for each statement' in sql
    assert 'knowledge_chunk' not in sql
    commands.clear()
    revision.downgrade()
    assert 'drop table recon.knowledge_history' in '\n'.join(commands).lower()


def test_revision_freezes_pattern_without_runtime_import():
    import ast
    tree = ast.parse(REVISION.read_text(encoding='utf-8'))
    assert not any(isinstance(node, ast.ImportFrom) and node.module == 'recon.item_ids'
                   for node in ast.walk(tree))
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == 'ITEM_ID_PATTERN' for target in node.targets)]
    assert len(assignments) == 1 and isinstance(assignments[0].value, ast.Constant)
    assert assignments[0].value.value == ITEM_ID_PATTERN


def test_history_subject_target_check_in_offline_sql(monkeypatch):
    revision = load_revision()
    statements = []
    monkeypatch.setattr(revision.op, 'execute', lambda sql: statements.append(str(sql)))
    revision.upgrade()
    history = next(sql for sql in statements if 'CREATE TABLE recon.knowledge_history' in sql)
    normalized = ' '.join(history.lower().split())
    assert "subject in ('edition','access')" in normalized
    assert 'doc_id is not null' in normalized
    assert 'version is not null' in normalized
    assert 'relation_id is null' in normalized
    assert "subject = 'relation'" in normalized
    assert 'relation_id is not null' in normalized


def test_alembic_config_paths_allow_spaces(tmp_path):
    from alembic.config import Config
    repo = Path(__file__).resolve().parents[1]
    root = tmp_path / 'repository with spaces'
    root.mkdir()
    config_file = root / 'alembic.ini'
    config_file.write_text((repo / 'alembic.ini').read_text(encoding='utf-8'), encoding='utf-8', newline='\n')
    config = Config(str(config_file))
    assert [Path(path) for path in config.get_prepend_sys_paths_list()] == [root / 'src', root]
    assert Path(config.get_main_option('script_location')) == root / 'migrations'


def test_kms_path_is_mutable_and_historical(monkeypatch):
    revision = load_revision()
    statements = []
    monkeypatch.setattr(revision.op, 'execute', lambda sql: statements.append(str(sql)))
    revision.upgrade()
    history = next(sql for sql in statements if 'CREATE TABLE recon.knowledge_history' in sql)
    guard = next(sql for sql in statements if 'CREATE FUNCTION recon.protect_knowledge_doc' in sql)
    assert "'kms_path'" in history
    assert 'NEW.kms_path' not in guard and 'OLD.kms_path' not in guard


def test_review_v4_v7_history_shape_and_truncate_guards(monkeypatch):
    revision = load_revision()
    statements = []
    monkeypatch.setattr(revision.op, 'execute', lambda sql: statements.append(str(sql)))
    revision.upgrade()
    sql = ' '.join(' '.join(statements).lower().split())
    assert 'before truncate on recon.knowledge_doc ' in sql
    assert 'before truncate on recon.knowledge_doc_item ' in sql
    assert "subject = 'relation' and relation_id is not null and doc_id is null and version is null" in sql
    assert "subject = 'edition' and field in ('effective_from','effective_to','approval_status','kms_path')" in sql
    assert "subject = 'access' and field in ('access_scope','present')" in sql
    assert "subject = 'relation' and field = 'approval_status'" in sql
