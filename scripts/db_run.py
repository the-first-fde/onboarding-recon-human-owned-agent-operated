"""Run a database command with credentials for just one role."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROLE_KEYS = {
    "runtime": frozenset({"RECON_DATABASE_URL"}),
    "migration": frozenset({"RECON_DB_MIGRATION_URL", "RECON_DB_APP_ROLE"}),
    "admin": frozenset({
        "POSTGRES_USER", "POSTGRES_DB", "POSTGRES_PASSWORD", "RECON_DB_PORT",
        "RECON_DB_ADMIN_URL", "RECON_DB_APP_PASSWORD", "RECON_DATABASE_URL",
        "RECON_DB_MIGRATION_URL", "RECON_DB_MIGRATION_PASSWORD", "RECON_DB_APP_ROLE",
        "RECON_DB_TESTS",
    }),
}
ROLE_FILES = {"admin": ".env", "migration": ".env.migration", "runtime": ".env.runtime"}
CREDENTIAL_KEYS = ROLE_KEYS["admin"] - {"POSTGRES_USER", "POSTGRES_DB", "RECON_DB_PORT", "RECON_DB_TESTS"}


def _read_role_file(name: str, allowed: frozenset[str]) -> dict[str, str]:
    if not name.startswith('.env') or any(part in name for part in ('/', '\\', '..')):
        raise ValueError
    candidate = next((entry for entry in Path.cwd().iterdir() if entry.name == name), None)
    if (candidate is None or candidate.is_symlink()
            or (hasattr(candidate, 'is_junction') and candidate.is_junction())
            or not candidate.is_file()):
        raise ValueError
    entries = {}
    for line in candidate.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or key not in allowed or key in entries or not value.strip() or "\x00" in value:
            raise ValueError
        entries[key] = value
    return entries


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(usage="%(prog)s {admin,migration,runtime} [--env-file PATH] -- COMMAND ...")
    parser.add_argument("role", choices=ROLE_KEYS)
    parser.add_argument("--env-file")
    if args == ["--help"] or args == ["-h"]:
        parser.print_help()
        return 0
    if "--" not in args:
        parser.error("A command after -- is required")
    boundary = args.index("--")
    options = parser.parse_args(args[:boundary])
    command = args[boundary + 1:]
    if not command:
        parser.error("A command after -- is required")
    try:
        name = ROLE_FILES[options.role] if options.env_file is None else options.env_file
        entries = _read_role_file(name, ROLE_KEYS[options.role])
    except (OSError, ValueError, RuntimeError):
        print("Invalid database environment file", file=sys.stderr)
        return 2

    env = {key: value for key, value in os.environ.items()
           if key.upper() not in CREDENTIAL_KEYS and not key.upper().startswith("PG")}
    env.update(entries)
    try:
        return subprocess.run(command, env=env).returncode
    except (OSError, ValueError):
        print("Could not start database command", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
