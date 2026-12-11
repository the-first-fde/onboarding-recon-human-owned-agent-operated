"""Grant only the runtime privileges approved for the KMS schema."""
import os

from alembic import op
from sqlalchemy import text

revision = '0002_runtime_grants'
down_revision = '0001_kms_schema'
branch_labels = None
depends_on = None

_TABLES = {
    'alembic_version': (('SELECT',), ()),
    'index_version': (('SELECT', 'INSERT'), ('status', 'activated_at', 'retired_at')),
    'knowledge_doc': (('SELECT', 'INSERT'), ('effective_from', 'effective_to', 'kms_path', 'approval_status', 'file_hash', 'approval_source_kind', 'approval_source_path', 'approval_source_hash')),
    'knowledge_pending': (('SELECT', 'INSERT', 'DELETE'), ('content_hash', 'file_hash', 'kms_path', 'last_seen_index_version_id')),
    'knowledge_doc_item': (('SELECT', 'INSERT'), ()),
    'index_version_doc': (('SELECT', 'INSERT'), ()),
    'access_current': (('SELECT', 'INSERT', 'DELETE'), ('access_scope', 'source_file_hash', 'updated_at')),
    'doc_relation': (('SELECT', 'INSERT'), ('approval_status', 'origin_hash', 'approval_source_hash')),
    'knowledge_history': (('SELECT', 'INSERT'), ()),
    'access_sync_state': (('SELECT', 'INSERT'), ('status', 'checked_at', 'manifest_digest')),
}
_SEQUENCES = ('index_version_index_version_id_seq', 'doc_relation_relation_id_seq', 'knowledge_history_history_id_seq')


def _role(conn):
    name = os.environ.get('RECON_DB_APP_ROLE')
    if not name:
        raise RuntimeError('RECON_DB_APP_ROLE is required')
    valid = conn.execute(text("""WITH RECURSIVE memberships(member, roleid) AS (
        SELECT member, roleid FROM pg_auth_members
        UNION SELECT m.member, p.roleid FROM memberships m JOIN pg_auth_members p ON p.member=m.roleid),
        schema_usage AS (
            SELECT DISTINCT a.grantee
            FROM pg_namespace n CROSS JOIN LATERAL aclexplode(n.nspacl) a
            WHERE n.nspname='recon' AND a.privilege_type='USAGE' AND a.grantee<>n.nspowner)
        SELECT EXISTS (
        SELECT 1 FROM pg_roles r WHERE r.rolname=:role AND r.rolcanlogin
        AND NOT (r.rolsuper OR r.rolcreatedb OR r.rolcreaterole OR r.rolreplication OR r.rolbypassrls)
        AND r.rolname <> current_user
        AND has_database_privilege(r.oid, current_database(), 'CONNECT')
        AND (SELECT array_agg(grantee) FROM schema_usage) = ARRAY[r.oid]
        AND EXISTS (SELECT 1 FROM pg_roles migrator_role WHERE migrator_role.rolname=current_user AND migrator_role.rolcanlogin
            AND NOT (migrator_role.rolsuper OR migrator_role.rolcreatedb OR migrator_role.rolcreaterole OR migrator_role.rolreplication OR migrator_role.rolbypassrls)
            AND NOT EXISTS (SELECT 1 FROM pg_auth_members WHERE member=migrator_role.oid))
        AND NOT EXISTS (SELECT 1 FROM pg_auth_members WHERE member=r.oid)
        AND NOT EXISTS (SELECT 1 FROM memberships m JOIN pg_roles x
            ON (m.member=r.oid AND x.oid=m.roleid) OR (m.roleid=r.oid AND x.oid=m.member)
            WHERE x.rolname=current_user OR x.rolsuper OR x.rolcreaterole OR x.rolcreatedb)
        AND NOT EXISTS (SELECT 1 FROM pg_namespace n WHERE n.nspname='recon' AND n.nspowner=r.oid)
        AND NOT EXISTS (SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname='recon' AND c.relowner=r.oid)
        AND NOT EXISTS (SELECT 1 FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace WHERE n.nspname='recon' AND p.proowner=r.oid)
        AND NOT EXISTS (SELECT 1 FROM pg_type t JOIN pg_namespace n ON n.oid=t.typnamespace WHERE n.nspname='recon' AND t.typowner=r.oid)
        AND NOT EXISTS (SELECT 1 FROM pg_shdepend d CROSS JOIN LATERAL pg_identify_object(d.classid,d.objid,d.objsubid) i
            WHERE d.dbid=(SELECT oid FROM pg_database WHERE datname=current_database()) AND d.deptype='o'
              AND d.refclassid='pg_authid'::regclass AND d.refobjid=r.oid AND i.schema='recon'))"""), {'role': name}).scalar_one()
    if not valid:
        raise RuntimeError('Invalid runtime role')
    return conn.dialect.identifier_preparer.quote_identifier(name)


def upgrade():
    conn = op.get_bind()
    role = _role(conn)
    conn.exec_driver_sql(f'REVOKE ALL PRIVILEGES ON ALL TABLES IN SCHEMA recon FROM {role}, PUBLIC')
    conn.exec_driver_sql(f'REVOKE ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA recon FROM {role}, PUBLIC')
    conn.exec_driver_sql(f'REVOKE ALL PRIVILEGES ON ALL FUNCTIONS IN SCHEMA recon FROM {role}, PUBLIC')
    # Table-level REVOKE does not remove column grants.
    cols = conn.execute(text("""SELECT c.relname,a.attname FROM pg_attribute a JOIN pg_class c ON c.oid=a.attrelid
        JOIN pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname='recon' AND c.relkind IN ('r','p','v','m','f')
        AND a.attnum>0 AND NOT a.attisdropped ORDER BY c.relname,a.attnum""")).all()
    quote = conn.dialect.identifier_preparer.quote_identifier
    for table, col in cols:
        conn.exec_driver_sql(f'REVOKE SELECT ({quote(col)}), INSERT ({quote(col)}), UPDATE ({quote(col)}), REFERENCES ({quote(col)}) ON recon.{quote(table)} FROM {role}, PUBLIC')
    quote = conn.dialect.identifier_preparer.quote_identifier
    for table, (privileges, columns) in _TABLES.items():
        conn.exec_driver_sql(f'GRANT {", ".join(privileges)} ON TABLE recon.{quote(table)} TO {role}')
        if columns:
            conn.exec_driver_sql(f'GRANT UPDATE ({", ".join(quote(c) for c in columns)}) ON TABLE recon.{quote(table)} TO {role}')
    for seq in _SEQUENCES:
        conn.exec_driver_sql(f'GRANT SELECT ON SEQUENCE recon.{quote(seq)} TO {role}')


def downgrade():
    conn = op.get_bind()
    role = _role(conn)
    conn.exec_driver_sql(f'REVOKE ALL PRIVILEGES ON ALL TABLES IN SCHEMA recon FROM {role}')
    conn.exec_driver_sql(f'REVOKE ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA recon FROM {role}')
    conn.exec_driver_sql(f'REVOKE ALL PRIVILEGES ON ALL FUNCTIONS IN SCHEMA recon FROM {role}')
    quote = conn.dialect.identifier_preparer.quote_identifier
    cols = conn.execute(text("""SELECT c.relname,a.attname FROM pg_attribute a JOIN pg_class c ON c.oid=a.attrelid
        JOIN pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname='recon' AND c.relkind IN ('r','p','v','m','f')
        AND a.attnum>0 AND NOT a.attisdropped ORDER BY c.relname,a.attnum""")).all()
    for table, col in cols:
        conn.exec_driver_sql(f'REVOKE SELECT ({quote(col)}), INSERT ({quote(col)}), UPDATE ({quote(col)}), REFERENCES ({quote(col)}) ON recon.{quote(table)} FROM {role}')
