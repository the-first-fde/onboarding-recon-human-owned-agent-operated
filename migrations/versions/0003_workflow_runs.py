"""Install the pinned PostgreSQL checkpoint schema and workflow ledgers."""
from importlib import import_module

from alembic import op

revision = "0003_workflow_runs"
down_revision = "0002_runtime_grants"
branch_labels = None
depends_on = None

# langgraph-checkpoint-postgres 3.2.1. Empty tables do not need concurrent indexes.
CHECKPOINT_DDL = (
    """CREATE TABLE IF NOT EXISTS checkpoint_migrations (
    v INTEGER PRIMARY KEY
);""",
    """CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    type TEXT,
    checkpoint JSONB NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}',
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);""",
    """CREATE TABLE IF NOT EXISTS checkpoint_blobs (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    channel TEXT NOT NULL,
    version TEXT NOT NULL,
    type TEXT NOT NULL,
    blob BYTEA,
    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
);""",
    """CREATE TABLE IF NOT EXISTS checkpoint_writes (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    channel TEXT NOT NULL,
    type TEXT,
    blob BYTEA NOT NULL,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);""",
    """ALTER TABLE checkpoint_blobs ALTER COLUMN blob DROP not null;""",
    """SELECT 1;""",
    """CREATE INDEX IF NOT EXISTS checkpoints_thread_id_idx ON checkpoints(thread_id);""",
    """CREATE INDEX IF NOT EXISTS checkpoint_blobs_thread_id_idx ON checkpoint_blobs(thread_id);""",
    """CREATE INDEX IF NOT EXISTS checkpoint_writes_thread_id_idx ON checkpoint_writes(thread_id);""",
    """ALTER TABLE checkpoint_writes ADD COLUMN IF NOT EXISTS task_path TEXT NOT NULL DEFAULT '';""",
)

_TABLES = {
    "checkpoint_migrations": ((), ()),
    "checkpoints": (("SELECT", "INSERT"), ("checkpoint", "metadata")),
    "checkpoint_blobs": (("SELECT", "INSERT"), ()),
    "checkpoint_writes": (("SELECT", "INSERT"), ("channel", "type", "blob")),
    "workflow_run": (("SELECT", "INSERT"), (
        "lifecycle", "analysis", "reason", "steps", "proposal_ids", "prompt_version",
        "execution_epoch", "finished_at", "updated_at",
    )),
    "workflow_step_digest": (("SELECT", "INSERT"), ()),
    "workflow_run_knowledge": (("SELECT", "INSERT"), ()),
    "workflow_audit": (("SELECT", "INSERT"), ()),
    "review_round": (("SELECT", "INSERT"), ()),
    "review_decision": (("SELECT", "INSERT"), ()),
}

_DIGESTS = ("knowledge_digest", "rules_digest", "policy_digest", "decisions_digest", "prompt_digest")
_IMMUTABLE = ("workflow_run_knowledge", "workflow_step_digest", "workflow_audit", "review_round", "review_decision")
_REF = "^[A-Za-z0-9가-힣ㄱ-ㅎㅏ-ㅣ_.:#/\\-]{1,128}$"
_PROPOSAL = "^[A-Za-z0-9][A-Za-z0-9._@/\\-]{0,127}$"


def upgrade():
    conn = op.get_bind()
    role = import_module("migrations.versions.0002_runtime_grants")._role(conn)
    for ddl in CHECKPOINT_DDL:
        conn.exec_driver_sql(ddl)
    op.execute(f"INSERT INTO recon.checkpoint_migrations(v) SELECT generate_series(0, {len(CHECKPOINT_DDL) - 1})")
    digests = ", ".join(f"{name} text NOT NULL CHECK ({name} ~ '^[0-9a-f]{{64}}$')" for name in _DIGESTS)
    op.execute(f"""CREATE TABLE recon.workflow_run (
        run_id text PRIMARY KEY CHECK (run_id ~ '^run-[0-9a-f]{{32}}$'),
        thread_id text UNIQUE NOT NULL CHECK (thread_id ~ '^[0-9a-f]{{8}}-[0-9a-f]{{4}}-4[0-9a-f]{{3}}-[89ab][0-9a-f]{{3}}-[0-9a-f]{{12}}$'),
        requested_by text NOT NULL CHECK (requested_by ~ '{_REF}'),
        mode text NOT NULL CHECK (mode = 'evaluation'),
        as_of timestamptz NOT NULL,
        signal_ref text NOT NULL CHECK (signal_ref ~ '{_REF}'),
        rules_version text NOT NULL CHECK (rules_version ~ '{_REF}'),
        knowledge_version text NOT NULL CHECK (knowledge_version ~ '^sha256:[0-9a-f]{{64}}$'),
        graph_version text NOT NULL CHECK (graph_version ~ '{_REF}'),
        state_schema_version text NOT NULL CHECK (state_schema_version ~ '{_REF}'),
        {digests},
        lifecycle text NOT NULL DEFAULT 'running' CHECK (lifecycle IN ('running', 'completed', 'failed')),
        analysis text CHECK (analysis IN ('analyzed', 'not_applicable', 'needs_review', 'not_measured', 'unsupported')),
        reason text CHECK (reason ~ '^[a-z][a-z0-9_]{{0,63}}$'),
        steps jsonb NOT NULL DEFAULT '[]' CHECK (jsonb_typeof(steps) = 'array'),
        proposal_ids text[] NOT NULL DEFAULT '{{}}',
        prompt_version text CHECK (prompt_version ~ '{_REF}'),
        execution_epoch bigint NOT NULL DEFAULT 0 CHECK (execution_epoch >= 0),
        created_at timestamptz NOT NULL DEFAULT now(),
        updated_at timestamptz NOT NULL DEFAULT now(),
        finished_at timestamptz,
        CHECK ((lifecycle = 'running') = (finished_at IS NULL)),
        CHECK ((lifecycle = 'completed') = (analysis IS NOT NULL)),
        CHECK ((lifecycle = 'running') = (reason IS NULL))
    )""")
    op.execute("""CREATE TABLE recon.workflow_run_knowledge (
        run_id text NOT NULL REFERENCES recon.workflow_run,
        doc_id text NOT NULL, version text NOT NULL,
        access_scope text NOT NULL CHECK (access_scope IN ('llm_allowed', 'code_only')),
        PRIMARY KEY (run_id, doc_id, version),
        FOREIGN KEY (doc_id, version) REFERENCES recon.knowledge_doc (doc_id, version)
    )""")
    op.execute("""CREATE TABLE recon.workflow_step_digest (
        run_id text NOT NULL REFERENCES recon.workflow_run,
        node text NOT NULL CHECK (node IN ('collect', 'classify_signal', 'select_template',
                                         'draft', 'judge_rules', 'verify_reflection')),
        digest text NOT NULL CHECK (digest ~ '^[0-9a-f]{64}$'),
        recorded_at timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (run_id, node)
    )""")
    op.execute(f"""CREATE TABLE recon.workflow_audit (
        audit_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        run_id text NOT NULL REFERENCES recon.workflow_run,
        execution_epoch bigint NOT NULL CHECK (execution_epoch >= 0),
        event text NOT NULL CHECK (event IN ('run_started', 'run_finished', 'resume_requested',
            'run_resumed', 'resume_refused', 'run_abandoned', 'checkpoints_purged', 'decision_recorded',
            'decision_duplicate', 'decision_conflict')),
        refusal_audit_id bigint REFERENCES recon.workflow_audit(audit_id),
        CHECK ((event = 'run_abandoned') = (refusal_audit_id IS NOT NULL)),
        actor_ref text NOT NULL CHECK (actor_ref ~ '{_REF}'),
        reason text CHECK (reason ~ '^[a-z][a-z0-9_]{{0,63}}$'),
        graph_version text NOT NULL CHECK (graph_version ~ '{_REF}'),
        state_schema_version text NOT NULL CHECK (state_schema_version ~ '{_REF}'),
        recorded_at timestamptz NOT NULL DEFAULT now()
    )""")
    op.execute(f"""CREATE TABLE recon.review_round (
        run_id text NOT NULL REFERENCES recon.workflow_run,
        proposal_id text NOT NULL CHECK (proposal_id ~ '{_PROPOSAL}'),
        decision_version integer NOT NULL CHECK (decision_version >= 1),
        round_ref text UNIQUE NOT NULL CHECK (round_ref ~ '^round-[0-9a-f]{{32}}$'),
        subject_digest text NOT NULL CHECK (subject_digest ~ '^[0-9a-f]{{64}}$'),
        opened_at timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (run_id, proposal_id, decision_version)
    )""")
    op.execute(f"""CREATE TABLE recon.review_decision (
        run_id text NOT NULL,
        proposal_id text NOT NULL,
        decision_version integer NOT NULL,
        decision text NOT NULL CHECK (decision IN ('approve', 'reject')),
        decided_by text NOT NULL CHECK (decided_by ~ '{_REF}'),
        recorded_at timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (run_id, proposal_id, decision_version),
        FOREIGN KEY (run_id, proposal_id, decision_version) REFERENCES recon.review_round
    )""")
    for table in _IMMUTABLE:
        op.execute(f"""CREATE TRIGGER {table}_immutable BEFORE UPDATE OR DELETE ON recon.{table}
                       FOR EACH ROW EXECUTE FUNCTION recon.reject_immutable()""")
        op.execute(f"""CREATE TRIGGER {table}_no_truncate BEFORE TRUNCATE ON recon.{table}
                       FOR EACH STATEMENT EXECUTE FUNCTION recon.reject_immutable()""")
        if table not in {"review_round", "workflow_run_knowledge"}:
            op.execute(f"""CREATE TRIGGER {table}_timestamp BEFORE INSERT ON recon.{table}
                           FOR EACH ROW EXECUTE FUNCTION recon.history_recorded_at()""")
    fixed = ("run_id", "thread_id", "requested_by", "mode", "as_of", "signal_ref",
             "rules_version", "knowledge_version", "graph_version", "state_schema_version",
             "created_at", *_DIGESTS)
    new = ", ".join(f"NEW.{name}" for name in fixed)
    old = ", ".join(f"OLD.{name}" for name in fixed)
    op.execute(f"""CREATE FUNCTION recon.protect_workflow_run() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
          IF TG_OP = 'DELETE' THEN RAISE EXCEPTION 'immutable_record'; END IF;
          IF OLD.lifecycle <> 'running' OR ROW({new}) IS DISTINCT FROM ROW({old})
          THEN RAISE EXCEPTION 'immutable_record'; END IF;
          RETURN NEW;
        END; $$""")
    op.execute("""CREATE TRIGGER workflow_run_immutable BEFORE UPDATE OR DELETE ON recon.workflow_run
                   FOR EACH ROW EXECUTE FUNCTION recon.protect_workflow_run()""")
    op.execute("""CREATE TRIGGER workflow_run_no_truncate BEFORE TRUNCATE ON recon.workflow_run
                   FOR EACH STATEMENT EXECUTE FUNCTION recon.reject_immutable()""")
    conn.exec_driver_sql(f"REVOKE ALL ON FUNCTION recon.protect_workflow_run() FROM PUBLIC, {role}")
    for table, (privileges, columns) in _TABLES.items():
        conn.exec_driver_sql(f"REVOKE ALL ON TABLE recon.{table} FROM PUBLIC, {role}")
        if privileges:
            conn.exec_driver_sql(f"GRANT {', '.join(privileges)} ON TABLE recon.{table} TO {role}")
        if columns:
            conn.exec_driver_sql(f"GRANT UPDATE ({', '.join(columns)}) ON TABLE recon.{table} TO {role}")


def downgrade():
    conn = op.get_bind()
    import_module("migrations.versions.0002_runtime_grants")._role(conn)
    for table in ("review_decision", "review_round", "workflow_audit", "workflow_step_digest",
                  "workflow_run_knowledge", "workflow_run", "checkpoint_writes", "checkpoint_blobs", "checkpoints",
                  "checkpoint_migrations"):
        op.execute(f"DROP TABLE recon.{table}")
    op.execute("DROP FUNCTION recon.protect_workflow_run()")
