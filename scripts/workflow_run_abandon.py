"""Abandon a permanently refused workflow using the migration role."""
from __future__ import annotations

import argparse
import os
import re

from recon.access import is_safe_ref
from recon.db import DbError, assert_migration_environment, connect_psycopg, load_migration_settings
from recon.workflow.checkpoint import DatabaseDriverError, open_checkpointer
from recon.workflow.ledger import abandon_run
from recon.workflow.state import ABANDONABLE_REASONS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--approved-by", required=True)
    parser.add_argument("--refusal-id", required=True)
    parser.add_argument("--reason", choices=sorted(ABANDONABLE_REASONS), required=True)
    args = parser.parse_args(argv)
    if not args.refusal_id.isascii() or not args.refusal_id.isdecimal() or int(args.refusal_id) <= 0:
        parser.error("invalid_abandon_request")
    if not re.fullmatch(r"run-[a-f0-9]{32}", args.run_id) or not all(
        map(is_safe_ref, (args.run_id, args.approved_by))
    ):
        parser.error("invalid_abandon_request")
    try:
        assert_migration_environment(os.environ)
        with connect_psycopg(load_migration_settings(), autocommit=True) as conn:
            open_checkpointer(conn)
            abandon_run(conn, args.run_id, int(args.refusal_id), args.approved_by, args.reason)
    except (DbError, DatabaseDriverError):
        parser.exit(1, "db_unavailable\n")
    except ValueError as error:
        code = str(error)
        parser.exit(1, (code if code in {"run_busy", "run_not_abandonable"}
                        else "invalid_abandon_request") + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
