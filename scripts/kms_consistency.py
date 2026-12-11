"""Report KMS table digests and sequence state without document contents."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))
from recon.db import DbError, DbConfigError, DbAuthError, DbConnectionError, DbExtensionError, assert_runtime_environment, classify_error, create_engine, load_settings
from recon.kms_db import KmsImportError, consistency, is_dbapi_error


def main():
    try:
        assert_runtime_environment(os.environ)
    except DbConfigError as error:
        print(f'DbConfigError: {error}', file=sys.stderr)
        return 2
    engine = None
    try:
        engine = create_engine(load_settings())
        print(json.dumps(consistency(engine), ensure_ascii=False, sort_keys=True))
        return 0
    except KmsImportError as error:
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
        print('kms_consistency_failed', file=sys.stderr)
        return 2
    finally:
        if engine is not None:
            engine.dispose()


if __name__ == '__main__':
    sys.exit(main())
