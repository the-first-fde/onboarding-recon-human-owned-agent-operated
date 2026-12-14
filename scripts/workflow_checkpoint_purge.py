"""Purge a terminal workflow's checkpoints using the migration role."""
from __future__ import annotations

import argparse
import os
import re

from recon.access import is_safe_ref
from recon.db import DbError, assert_migration_environment, connect_psycopg, load_migration_settings
from recon.workflow.checkpoint import DatabaseDriverError, open_checkpointer
from recon.workflow.ledger import purge_checkpoints


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--approved-by", required=True)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"run-[a-f0-9]{32}", args.run_id) or not is_safe_ref(args.approved_by):
        parser.error("invalid_purge_request")
    try:
        assert_migration_environment(os.environ)
        with connect_psycopg(load_migration_settings(), autocommit=True) as conn:
            open_checkpointer(conn)
            purge_checkpoints(conn, args.run_id, args.approved_by)
    except (DbError, DatabaseDriverError):
        parser.exit(1, "db_unavailable\n")
    except ValueError:
        parser.exit(1, "run_not_terminal\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
