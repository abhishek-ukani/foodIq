-- Milestone 0: dedicated `ml` schema for AI artifacts
-- Keeps embeddings, model metadata, and eval results out of the
-- transactional schema so Milestone 1+ never has to touch `order`/`product` DDL.

CREATE SCHEMA IF NOT EXISTS ml;

-- pgvector is installed here (not used until Milestone 1) so the schema
-- is ready and the extension version is pinned from day one.
CREATE EXTENSION IF NOT EXISTS vector;

-- Tracks every materialized/derived table the ML pipeline owns, so later
-- milestones (and the eval harness in M8) can introspect what's available
-- without hardcoding table names everywhere.
CREATE TABLE IF NOT EXISTS ml.artifact_registry (
    id              BIGSERIAL PRIMARY KEY,
    artifact_name   TEXT NOT NULL UNIQUE,       -- e.g. 'analytics_view', 'item_embeddings'
    artifact_type   TEXT NOT NULL,              -- 'view' | 'materialized_view' | 'table' | 'model'
    schema_name     TEXT NOT NULL DEFAULT 'ml',
    description     TEXT,
    source_milestone TEXT,                      -- e.g. 'M0', 'M1'
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

COMMENT ON SCHEMA ml IS 'AI/ML artifacts for FoodIQ: embeddings, analytics views, model metadata, eval results. Kept separate from transactional schema.';
COMMENT ON TABLE ml.artifact_registry IS 'Self-documenting catalog of every table/view this ML pipeline creates, across all milestones.';
