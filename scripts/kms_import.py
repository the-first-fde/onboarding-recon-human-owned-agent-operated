"""Import the fixed repository file KMS into PostgreSQL."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from recon.access import KnowledgePolicyError
from recon.db import DbError, DbConfigError, DbAuthError, DbConnectionError, DbExtensionError, assert_runtime_environment, classify_error, create_engine, load_settings
from recon.kms_db import KmsImportError, import_knowledge, is_dbapi_error
from recon.snapshot import ObservationAmbiguous


class _SafeParser(argparse.ArgumentParser):
    def error(self, message):
        raise KmsImportError('kms_import_failed')


def main(argv=None):
    try:
        assert_runtime_environment(os.environ)
    except DbConfigError as error:
        print(f'DbConfigError: {error}', file=sys.stderr)
        return 2
    parser = _SafeParser()
    parser.add_argument('--allow-replay-assumptions', action='store_true')
    engine = None
    try:
        args = parser.parse_args(argv)
        engine = create_engine(load_settings())
        changed = import_knowledge(engine, ROOT / 'data' / 'knowledge', ROOT / 'rules' / 'derived_docs.yaml', trusted_root=ROOT, allow_replay=args.allow_replay_assumptions)
        print('imported' if changed else 'unchanged')
        return 0
    except (KmsImportError, KnowledgePolicyError, ObservationAmbiguous) as error:
        print(error.code, file=sys.stderr)
        return 2
    except DbError as error:
        print(type(error).__name__, file=sys.stderr)
        return {DbConfigError: 2, DbAuthError: 3, DbConnectionError: 4, DbExtensionError: 5}.get(type(error), 4)
    except Exception as error:
        if is_dbapi_error(error):
            failure = classify_error(error)
            print(type(failure).__name__, file=sys.stderr)
            return {DbAuthError: 3, DbConnectionError: 4}.get(type(failure), 4)
        print('kms_import_failed', file=sys.stderr)
        return 2
    finally:
        if engine is not None:
            engine.dispose()


if __name__ == '__main__':
    sys.exit(main())
