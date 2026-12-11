"""Create the file KMS index and append-only history in recon."""
from alembic import op

revision = '0001_kms_schema'
down_revision = None
branch_labels = None
depends_on = None

# A revision is immutable: this is the pattern in force when it was authored.
ITEM_ID_PATTERN = r"^ON-(0[1-9]|[1-9][0-9]{1,3})$"
ITEM_ID_CHECK = f"item_id ~ '{ITEM_ID_PATTERN}'"
_HASH = "'^[0-9a-f]{64}$'"
_STATUS = "'approved','pending','rejected','revoked','withdrawn'"
_SOURCE = "'kms_file_policy','repo_rules_file','repo_approval_list'"


def upgrade():
    op.execute(f"""CREATE TABLE recon.index_version (
        index_version_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        status text NOT NULL CHECK (status IN ('building','active','retired')),
        created_at timestamptz NOT NULL DEFAULT now(), activated_at timestamptz,
        retired_at timestamptz, manifest_digest text NOT NULL CHECK (manifest_digest ~ {_HASH}))""")
    op.execute("CREATE UNIQUE INDEX index_version_one_active ON recon.index_version (status) WHERE status = 'active'")
    op.execute(f"""CREATE TABLE recon.knowledge_doc (
        doc_id text NOT NULL, version text NOT NULL,
        kind text NOT NULL CHECK (kind IN ('policy','procedure','rule','template','history','glossary')),
        title text NOT NULL, source text NOT NULL, kms_path text NOT NULL, body text NOT NULL,
        content_hash text NOT NULL CHECK (content_hash ~ {_HASH}),
        file_hash text NOT NULL CHECK (file_hash ~ {_HASH}),
        observed_at timestamptz NOT NULL, observed_basis text NOT NULL,
        observed_precision text NOT NULL CHECK (observed_precision IN ('second','day','month')),
        observed_kind text NOT NULL CHECK (observed_kind IN ('observed','replay_assumption')),
        first_index_version_id bigint NOT NULL REFERENCES recon.index_version(index_version_id),
        effective_from date NOT NULL, effective_to date,
        approval_status text NOT NULL CHECK (approval_status IN ({_STATUS})),
        approval_source_kind text NOT NULL CHECK (approval_source_kind IN ({_SOURCE})),
        approval_source_path text NOT NULL,
        approval_source_hash text NOT NULL CHECK (approval_source_hash ~ {_HASH}),
        PRIMARY KEY (doc_id, version), CHECK (effective_to IS NULL OR effective_to > effective_from))""")
    op.execute('CREATE INDEX knowledge_doc_effective ON recon.knowledge_doc (doc_id, effective_from)')
    op.execute(f"""CREATE TABLE recon.knowledge_pending (
        doc_id text NOT NULL, version text NOT NULL,
        content_hash text NOT NULL CHECK (content_hash ~ {_HASH}),
        file_hash text NOT NULL CHECK (file_hash ~ {_HASH}), kms_path text NOT NULL,
        first_seen_at timestamptz NOT NULL DEFAULT now(),
        last_seen_index_version_id bigint REFERENCES recon.index_version(index_version_id),
        PRIMARY KEY (doc_id, version))""")
    op.execute(f"""CREATE TABLE recon.knowledge_doc_item (
        doc_id text NOT NULL, version text NOT NULL, item_id text NOT NULL CHECK ({ITEM_ID_CHECK}),
        item_no integer GENERATED ALWAYS AS (substring(item_id FROM 4)::integer) STORED,
        PRIMARY KEY (doc_id, version, item_id),
        FOREIGN KEY (doc_id, version) REFERENCES recon.knowledge_doc(doc_id, version))""")
    op.execute('CREATE INDEX knowledge_doc_item_lookup ON recon.knowledge_doc_item (item_id)')
    op.execute(f"""CREATE TABLE recon.index_version_doc (
        index_version_id bigint NOT NULL REFERENCES recon.index_version(index_version_id),
        doc_id text NOT NULL, version text NOT NULL, file_hash text NOT NULL CHECK (file_hash ~ {_HASH}),
        PRIMARY KEY (index_version_id, doc_id, version),
        FOREIGN KEY (doc_id, version) REFERENCES recon.knowledge_doc(doc_id, version))""")
    op.execute(f"""CREATE TABLE recon.access_current (
        doc_id text NOT NULL, version text NOT NULL,
        access_scope text NOT NULL CHECK (access_scope IN ('llm_allowed','code_only')),
        source_file_hash text NOT NULL CHECK (source_file_hash ~ {_HASH}),
        updated_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (doc_id, version),
        FOREIGN KEY (doc_id, version) REFERENCES recon.knowledge_doc(doc_id, version))""")
    op.execute(f"""CREATE TABLE recon.doc_relation (
        relation_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        from_doc_id text NOT NULL, to_doc_id text, to_item_id text,
        relation_kind text NOT NULL CHECK (relation_kind IN ('derived_from','governs','co_cited')),
        approval_status text NOT NULL CHECK (approval_status IN ({_STATUS})),
        approval_source_kind text NOT NULL CHECK (approval_source_kind IN ({_SOURCE})),
        approval_source_path text NOT NULL,
        approval_source_hash text NOT NULL CHECK (approval_source_hash ~ {_HASH}),
        origin_path text NOT NULL, origin_hash text NOT NULL CHECK (origin_hash ~ {_HASH}),
        CHECK ((to_doc_id IS NULL) <> (to_item_id IS NULL)),
        CHECK (to_item_id IS NULL OR to_item_id ~ '{ITEM_ID_PATTERN}'))""")
    op.execute("""CREATE UNIQUE INDEX doc_relation_unique ON recon.doc_relation
        (from_doc_id, relation_kind, coalesce(to_doc_id,''), coalesce(to_item_id,''))""")
    op.execute("""CREATE TABLE recon.knowledge_history (
        history_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        subject text NOT NULL CHECK (subject IN ('edition','access','relation')),
        doc_id text, version text, relation_id bigint REFERENCES recon.doc_relation(relation_id),
        field text NOT NULL CHECK (field IN ('effective_from','effective_to','access_scope','approval_status','present','kms_path')),
        old_value jsonb, new_value jsonb, recorded_at timestamptz NOT NULL DEFAULT now(),
        changed_by text NOT NULL, basis text NOT NULL,
        index_version_id bigint REFERENCES recon.index_version(index_version_id),
        FOREIGN KEY (doc_id, version) REFERENCES recon.knowledge_doc(doc_id, version),
        CHECK ((subject IN ('edition','access') AND doc_id IS NOT NULL
                AND version IS NOT NULL AND relation_id IS NULL)
               OR (subject = 'relation' AND relation_id IS NOT NULL AND doc_id IS NULL AND version IS NULL)),
        CHECK ((subject = 'edition' AND field IN ('effective_from','effective_to','approval_status','kms_path'))
               OR (subject = 'access' AND field IN ('access_scope','present'))
               OR (subject = 'relation' AND field = 'approval_status')))""")
    op.execute('CREATE INDEX knowledge_history_lookup ON recon.knowledge_history (doc_id, version, field, recorded_at, history_id)')
    op.execute(f"""CREATE TABLE recon.access_sync_state (
        id integer PRIMARY KEY CHECK (id = 1),
        status text NOT NULL CHECK (status IN ('verified','syncing','failed')),
        checked_at timestamptz NOT NULL, manifest_digest text CHECK (manifest_digest ~ {_HASH}))""")
    op.execute("""CREATE FUNCTION recon.history_recorded_at() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN NEW.recorded_at := now(); RETURN NEW; END; $$""")
    op.execute("""CREATE FUNCTION recon.reject_immutable() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN RAISE EXCEPTION 'immutable_record'; END; $$""")
    op.execute("""CREATE FUNCTION recon.protect_knowledge_doc() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
          IF TG_OP = 'DELETE' THEN RAISE EXCEPTION 'immutable_record'; END IF;
          IF ROW(NEW.doc_id, NEW.version, NEW.kind, NEW.title, NEW.source,
                 NEW.body, NEW.content_hash, NEW.observed_at, NEW.observed_basis,
                 NEW.observed_precision, NEW.observed_kind, NEW.first_index_version_id)
             IS DISTINCT FROM
             ROW(OLD.doc_id, OLD.version, OLD.kind, OLD.title, OLD.source,
                 OLD.body, OLD.content_hash, OLD.observed_at, OLD.observed_basis,
                 OLD.observed_precision, OLD.observed_kind, OLD.first_index_version_id)
          THEN RAISE EXCEPTION 'immutable_record'; END IF;
          RETURN NEW;
        END; $$""")
    op.execute('CREATE TRIGGER knowledge_history_timestamp BEFORE INSERT ON recon.knowledge_history FOR EACH ROW EXECUTE FUNCTION recon.history_recorded_at()')
    op.execute('CREATE TRIGGER knowledge_history_immutable BEFORE UPDATE OR DELETE ON recon.knowledge_history FOR EACH ROW EXECUTE FUNCTION recon.reject_immutable()')
    op.execute('CREATE TRIGGER knowledge_history_no_truncate BEFORE TRUNCATE ON recon.knowledge_history FOR EACH STATEMENT EXECUTE FUNCTION recon.reject_immutable()')
    op.execute('CREATE TRIGGER knowledge_doc_immutable BEFORE UPDATE OR DELETE ON recon.knowledge_doc FOR EACH ROW EXECUTE FUNCTION recon.protect_knowledge_doc()')
    op.execute('CREATE TRIGGER knowledge_doc_no_truncate BEFORE TRUNCATE ON recon.knowledge_doc FOR EACH STATEMENT EXECUTE FUNCTION recon.reject_immutable()')
    op.execute('CREATE TRIGGER knowledge_doc_item_no_truncate BEFORE TRUNCATE ON recon.knowledge_doc_item FOR EACH STATEMENT EXECUTE FUNCTION recon.reject_immutable()')
    op.execute('CREATE TRIGGER knowledge_doc_item_immutable BEFORE UPDATE OR DELETE ON recon.knowledge_doc_item FOR EACH ROW EXECUTE FUNCTION recon.reject_immutable()')


def downgrade():
    for table in ('access_sync_state', 'knowledge_history', 'doc_relation', 'access_current',
                  'index_version_doc', 'knowledge_doc_item', 'knowledge_pending', 'knowledge_doc', 'index_version'):
        op.execute(f'DROP TABLE recon.{table}')
    for function in ('protect_knowledge_doc', 'reject_immutable', 'history_recorded_at'):
        op.execute(f'DROP FUNCTION recon.{function}()')
