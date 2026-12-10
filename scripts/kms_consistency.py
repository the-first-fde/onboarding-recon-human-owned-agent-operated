"""Report KMS table digests and sequence state without document contents."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))
from recon.db import DbError, create_engine, load_settings
from recon.kms_db import consistency


def main():
    engine = None
    try:
        engine = create_engine(load_settings())
        print(json.dumps(consistency(engine), ensure_ascii=False, sort_keys=True))
        return 0
    except DbError as error:
        print(type(error).__name__, file=sys.stderr)
        return 2
    except Exception:
        print('kms_import_failed', file=sys.stderr)
        return 2
    finally:
        if engine is not None:
            engine.dispose()


if __name__ == '__main__':
    sys.exit(main())
