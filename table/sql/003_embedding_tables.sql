-- Milestone 1: Create tables for storing vector embeddings.
-- 1. ml.menu_embeddings: unified catalog for products and thalis.
-- 2. ml.order_embeddings: transaction summaries.

CREATE TABLE IF NOT EXISTS ml.menu_embeddings (
    id SERIAL PRIMARY KEY,
    item_type VARCHAR(20) NOT NULL CHECK (item_type IN ('product', 'thali')),
    item_id UUID NOT NULL,
    text_content TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT unique_menu_item UNIQUE (item_type, item_id)
);

CREATE TABLE IF NOT EXISTS ml.order_embeddings (
    order_id UUID PRIMARY KEY,
    text_content TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Register these in the artifact registry
INSERT INTO ml.artifact_registry (artifact_name, artifact_type, schema_name, description, source_milestone)
VALUES 
    ('menu_embeddings', 'table', 'ml', 'Stores 384-dimensional vector embeddings for menu items (products and thalis).', 'M1'),
    ('order_embeddings', 'table', 'ml', 'Stores 384-dimensional vector embeddings for transactional order summaries.', 'M1')
ON CONFLICT (artifact_name) DO UPDATE
    SET description = EXCLUDED.description,
        updated_at = NOW();
