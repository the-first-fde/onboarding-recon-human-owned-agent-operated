"""Credential boundaries across database command entry points."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / 'scripts' / 'db_run.py'
DB_KEYS = ('POSTGRES_PASSWORD', 'RECON_DB_ADMIN_URL', 'RECON_DB_MIGRATION_URL',
           'RECON_DB_MIGRATION_PASSWORD', 'RECON_DB_APP_PASSWORD', 'RECON_DATABASE_URL',
           'RECON_DB_APP_ROLE', 'PGPASSWORD', 'PGHOST', 'PGFUTURE')


@pytest.fixture(autouse=True)
def isolated_credentials(monkeypatch):
    from conftest import clear_db_credentials
    clear_db_credentials(monkeypatch)


@pytest.mark.parametrize('migration', [False, True])
def test_test_environment_cleanup_preserves_migration_credentials_when_needed(monkeypatch, migration):
    from conftest import clear_db_credentials

    keys = ('POSTGRES_PASSWORD', 'RECON_DB_ADMIN_URL', 'PGPASSWORD', 'PGPASSFILE',
            'RECON_DB_MIGRATION_URL', 'RECON_DB_MIGRATION_PASSWORD')
    for key in keys:
        monkeypatch.setenv(key.swapcase(), 'synthetic-marker')
    clear_db_credentials(monkeypatch, migration=migration)
    remaining = {key.upper() for key in os.environ}
    assert not remaining.intersection(keys[:4])
    assert remaining.intersection(keys[4:]) == (set(keys[4:]) if migration else set())


@pytest.mark.parametrize('kind', ['outside', 'wrong_name', 'directory', 'symlink', 'symlink_parent', 'symlink_loop'])
def test_launcher_rejects_unsafe_env_file(tmp_path, symlink_or_skip, kind):
    work = tmp_path / 'work'
    work.mkdir()
    good = work / '.env.runtime'
    good.write_text('RECON_DATABASE_URL=secret-marker\n', encoding='utf-8', newline='\n')
    if kind == 'outside':
        path = tmp_path / '.env.outside'
        path.write_text('RECON_DATABASE_URL=secret-marker\n', encoding='utf-8', newline='\n')
    elif kind == 'wrong_name':
        path = work / 'runtime'
        path.write_text('RECON_DATABASE_URL=secret-marker\n', encoding='utf-8', newline='\n')
    elif kind == 'directory':
        path = work / '.env.directory'
        path.mkdir()
    elif kind == 'symlink':
        path = work / '.env.link'
        symlink_or_skip(path, good)
    elif kind == 'symlink_loop':
        path = work / '.env.loop'
        symlink_or_skip(path, path)
    else:
        directory = work / 'directory'
        directory.mkdir()
        (directory / '.env.runtime').write_text('RECON_DATABASE_URL=secret-marker\n', encoding='utf-8', newline='\n')
        link = work / 'link'
        symlink_or_skip(link, directory, target_is_directory=True)
        path = link / '.env.runtime'
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), 'runtime', '--env-file', os.path.relpath(path, work), '--',
         sys.executable, '-c', 'print("unexpected launch")'],
        capture_output=True, text=True, encoding='utf-8', cwd=work)
    assert result.returncode == 2
    assert result.stdout == ''
    assert result.stderr.strip() == 'Invalid database environment file'


@pytest.mark.parametrize('name', ['nested/.env.runtime', './.env.runtime', '.env..runtime', '.env\\runtime', '', 'absolute'])
def test_launcher_rejects_pathlike_env_file(tmp_path, name):
    directory = tmp_path / 'nested'
    directory.mkdir()
    (directory / '.env.runtime').write_text('RECON_DATABASE_URL=runtime-marker\n', encoding='utf-8', newline='\n')
    (tmp_path / '.env.runtime').write_text('RECON_DATABASE_URL=runtime-marker\n', encoding='utf-8', newline='\n')
    if '..' in name:
        (tmp_path / name).write_text('RECON_DATABASE_URL=runtime-marker\n', encoding='utf-8', newline='\n')
    if name == 'absolute':
        name = str(tmp_path / '.env.runtime')
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), 'runtime', '--env-file', name, '--',
         sys.executable, '-c', 'import os; print(os.environ["RECON_DATABASE_URL"])'],
        capture_output=True, text=True, encoding='utf-8', cwd=tmp_path)
    assert result.returncode == 2
    assert result.stdout == ''
    assert result.stderr.strip() == 'Invalid database environment file'


@pytest.mark.parametrize(('role', 'entries'), [
    ('runtime', {'RECON_DATABASE_URL': 'runtime=a#b'}),
    ('migration', {'RECON_DB_MIGRATION_URL': 'migration-marker', 'RECON_DB_APP_ROLE': 'test-role'}),
    ('admin', {'POSTGRES_PASSWORD': 'admin-marker', 'RECON_DB_PORT': '55433', 'RECON_DB_TESTS': '0'}),
])
def test_launcher_isolates_child_environment(tmp_path, role, entries):
    path = tmp_path / '.env.role file'
    path.write_text('# example\n\n' + ''.join(f'{key}={value}\n' for key, value in entries.items()),
                    encoding='utf-8', newline='\n')
    code = ('import json, os, sys; '
            'print(json.dumps({k: os.environ[k] for k in json.loads(sys.argv[1]) if k in os.environ})); '
            'sys.exit(7)')
    parent = dict(os.environ, **dict.fromkeys(DB_KEYS, 'parent-credential-marker'), KEEP_ME='safe')
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), role, '--env-file', path.name, '--', sys.executable,
         '-c', code, json.dumps([*DB_KEYS, *entries, 'KEEP_ME'])],
        capture_output=True, text=True, encoding='utf-8', env=parent, cwd=tmp_path)
    assert result.returncode == 7, result.stderr
    assert json.loads(result.stdout) == {**entries, 'KEEP_ME': 'safe'}


@pytest.mark.parametrize('content', [
    'RECON_DB_ADMIN_URL=secret-marker\n',
    'RECON_DATABASE_URL=secret-marker\nRECON_DATABASE_URL=duplicate-marker\n',
    'RECON_DATABASE_URL= \n',
    'export RECON_DATABASE_URL=secret-marker\n',
])
def test_launcher_rejects_invalid_role_file_without_leaking_values(tmp_path, content):
    path = tmp_path / '.env.runtime'
    path.write_text(content, encoding='utf-8', newline='\n')
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), 'runtime', '--env-file', path.name, '--',
         sys.executable, '-c', 'print("unexpected launch")'],
        capture_output=True, text=True, encoding='utf-8', cwd=tmp_path)
    assert result.returncode == 2
    assert result.stdout == ''
    assert result.stderr.strip() == 'Invalid database environment file'


@pytest.mark.parametrize('key', DB_KEYS[:4])
@pytest.mark.parametrize('script', ['kms_import', 'kms_consistency', 'db_env'])
def test_runtime_entry_points_reject_privileged_environment(monkeypatch, capsys, key, script):
    from importlib import import_module

    for name in DB_KEYS[:4]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(key, 'credential-marker')
    main = import_module(f'scripts.{script}').main
    args = {'kms_import': ([],), 'kms_consistency': (), 'db_env': (['check'],)}
    assert main(*args[script]) == 2
    output = capsys.readouterr()
    assert output.out == ''
    assert output.err.strip() == 'DbConfigError: Runtime environment contains privileged database credentials'


@pytest.mark.parametrize('key', ['POSTGRES_PASSWORD', 'RECON_DB_ADMIN_URL'])
def test_alembic_rejects_administrative_environment_before_context(monkeypatch, key):
    import runpy
    from recon.db import DbConfigError

    monkeypatch.setenv(key, 'credential-marker')
    with pytest.raises(DbConfigError, match='^Migration environment contains administrative credentials$'):
        runpy.run_path(str(ROOT / 'migrations' / 'env.py'))


@pytest.mark.parametrize('key', ['PGPASSWORD', 'PGPASSFILE', 'postgres_password', 'ReCoN_Db_AdMiN_Url'])
@pytest.mark.parametrize('script', ['kms_import', 'kms_consistency', 'db_env', 'alembic'])
def test_entry_points_reject_credential_key_variants(monkeypatch, capsys, key, script):
    if os.name == 'nt' and key != key.upper():
        pytest.skip('Windows normalizes environment keys to uppercase')
    from importlib import import_module
    import runpy
    from recon.db import DbConfigError

    for name in list(os.environ):
        if name.upper() in {*DB_KEYS[:4], 'PGPASSWORD', 'PGPASSFILE'}:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(key, 'credential-marker')
    if script == 'alembic':
        with pytest.raises(DbConfigError, match='^Migration environment contains administrative credentials$'):
            runpy.run_path(str(ROOT / 'migrations' / 'env.py'))
    else:
        main = import_module(f'scripts.{script}').main
        args = {'kms_import': ([],), 'kms_consistency': (), 'db_env': (['check'],)}
        assert main(*args[script]) == 2
        output = capsys.readouterr()
        assert output.out == ''
        assert output.err.strip() == 'DbConfigError: Runtime environment contains privileged database credentials'


@pytest.mark.parametrize('check_name', ['assert_runtime_environment', 'assert_migration_environment'])
@pytest.mark.parametrize('key', ['postgres_password', 'ReCoN_Db_AdMiN_Url', 'pgpassword', 'PgPaSsFiLe'])
def test_environment_checks_normalize_mapping_keys(check_name, key):
    import recon.db as db

    with pytest.raises(db.DbConfigError):
        getattr(db, check_name)({key: 'credential-marker'})


@pytest.mark.skipif(os.name == 'nt', reason='Windows normalizes environment keys to uppercase')
@pytest.mark.parametrize('key', ['recon_db_migration_url', 'ReCoN_Db_MiGrAtIoN_PaSsWoRd'])
@pytest.mark.parametrize('script', ['kms_import', 'kms_consistency', 'db_env'])
def test_runtime_entry_points_reject_migration_key_variants(monkeypatch, capsys, key, script):
    from importlib import import_module

    for name in list(os.environ):
        if name.upper() in {*DB_KEYS[:4], 'PGPASSWORD', 'PGPASSFILE'}:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(key, 'credential-marker')
    main = import_module(f'scripts.{script}').main
    args = {'kms_import': ([],), 'kms_consistency': (), 'db_env': (['check'],)}
    assert main(*args[script]) == 2
    output = capsys.readouterr()
    assert output.out == ''
    assert output.err.strip() == 'DbConfigError: Runtime environment contains privileged database credentials'


@pytest.mark.parametrize('key', ['PGPASSWORD', 'PGPASSFILE', 'postgres_password', 'ReCoN_Db_AdMiN_Url'])
def test_launcher_removes_credential_key_variants(tmp_path, key):
    if os.name == 'nt' and key != key.upper():
        pytest.skip('Windows normalizes environment keys to uppercase')
    path = tmp_path / '.env.runtime'
    path.write_text('RECON_DATABASE_URL=runtime-marker\n', encoding='utf-8', newline='\n')
    parent = dict(os.environ)
    parent[key] = 'credential-marker'
    code = 'import json, os; print(json.dumps(dict(os.environ)))'
    result = subprocess.run(
        [sys.executable, str(LAUNCHER), 'runtime', '--env-file', path.name, '--', sys.executable, '-c', code],
        capture_output=True, text=True, encoding='utf-8', env=parent, cwd=tmp_path)
    assert result.returncode == 0
    child = json.loads(result.stdout)
    assert key.upper() not in {name.upper() for name in child}
    assert child['RECON_DATABASE_URL'] == 'runtime-marker'


@pytest.mark.parametrize(('left', 'right'), [('admin', 'app'), ('admin', 'migration'), ('app', 'migration')])
@pytest.mark.parametrize('admin_source', ['url', 'compose'])
def test_bootstrap_rejects_reused_passwords(left, right, admin_source):
    from recon.db import DbConfigError
    from scripts.db_env import _config

    passwords = {role: f'{role}-synthetic-password' for role in ('admin', 'app', 'migration')}
    admin_url_password = passwords['admin']
    passwords[left] = passwords[right]
    if admin_source == 'url':
        admin_url_password = passwords['admin']
    env = {
        'POSTGRES_PASSWORD': passwords['admin'],
        'RECON_DB_ADMIN_URL': f'postgresql+psycopg://admin:{admin_url_password}@127.0.0.1:5432/postgres',
        'RECON_DATABASE_URL': f'postgresql+psycopg://app:{passwords["app"]}@127.0.0.1:5432/recon',
        'RECON_DB_MIGRATION_URL': f'postgresql+psycopg://migration:{passwords["migration"]}@127.0.0.1:5432/recon',
        'RECON_DB_APP_PASSWORD': passwords['app'],
        'RECON_DB_MIGRATION_PASSWORD': passwords['migration'],
        'RECON_DB_APP_ROLE': 'app',
    }
    with pytest.raises(DbConfigError, match='^Database role passwords must be distinct$'):
        _config(env)
