-- Milestone 0: analytics_view
-- Denormalized, read-optimized materialized view at ORDER_ITEM grain.
-- Reused by: M1 (order summary text for embeddings), M2 (recommender
-- interaction matrix), M3 (demand forecasting time series), M5 (NL->SQL
-- analytics agent reads this instead of touching transactional tables).
--
-- Grain: one row per order_items row. Order-level and rating-level fields
-- repeat across an order's items by design — this is intentional
-- denormalization for read performance, not a bug.
--
-- NOTE on ratings: Rating is stored at (product OR thali, user, order)
-- grain, not at order_item grain. A single rating on a thali/product
-- attaches to every order_item in that order matching the same
-- product/thali, which is correct for "did they rate this thing in this
-- order" but means it is NOT safe to SUM(rating) across this view --
-- aggregate ratings from `ml.analytics_view_ratings` (or dedupe on
-- rating_id) if you need rating-level stats.
--
-- NOTE on table/schema names: this assumes Django's DEFAULT table naming
-- convention (everything in the `public` schema, table = `<app_label>_<model
-- name lowercased>`, e.g. `order_order`, `order_orderitems`,
-- `product_productvariant`). If any app overrides `db_table` in its Meta,
-- or you're using per-app Postgres schemas, run `\dt` against your actual
-- DB and adjust the FROM/JOIN table names below accordingly before running
-- this script. Do not assume these names are correct without checking.

CREATE SCHEMA IF NOT EXISTS ml;

DROP MATERIALIZED VIEW IF EXISTS ml.analytics_view;

CREATE MATERIALIZED VIEW ml.analytics_view AS
SELECT
    -- order-level
    o.id                            AS order_id,
    o.order_number,
    o.status                        AS order_status,
    o.payment_status,
    o.subtotal,
    o.tax_amount,
    o.shipping_charge,
    o.discount_amount,
    o.grand_total,
    o.scheduled_delivery_time,
    o.created_at                    AS order_created_at,
    o.special_instructions,

    -- meal slot
    ms.id                           AS meal_slot_id,
    ms.name                         AS meal_slot_name,
    ms.start_time                   AS meal_slot_start_time,
    ms.end_time                     AS meal_slot_end_time,

    -- customer
    u.id                            AS customer_id,
    u.username                      AS customer_username,
    u.user_type                     AS customer_type,

    -- order item
    oi.id                           AS order_item_id,
    CASE
        WHEN oi.thali_id IS NOT NULL THEN 'thali'
        ELSE 'variant'
    END                              AS item_type,
    COALESCE(oi.thali_id, oi.variant_id) AS item_id,
    COALESCE(t.name, p.title)       AS item_label,
    pv.sku,
    p.id                            AS product_id,
    p.category_id,
    p.product_type,
    p.description AS product_description,
    oi.quantity,
    oi.unit_price,
    oi.total_price,
    tc.thali_components,

    -- rating attached to this order for this product/thali (see grain note above)
    r.id                             AS rating_id,
    r.rating                         AS rating_value,
    r.review,

    -- fulfillment (most recent delivery row for the order, if any)
    d.status                         AS delivery_status,
    d.delivery_type,
    d.estimated_delivery_at,
    d.actual_delivery_at

FROM order_orderitems oi
JOIN order_order o
    ON o.id = oi.order_id
LEFT JOIN product_mealslot ms
    ON ms.id = o.meal_slot_id
LEFT JOIN authentication_user u
    ON u.id = o.customer_id
LEFT JOIN product_productvariant pv
    ON pv.id = oi.variant_id
LEFT JOIN product_product p
    ON p.id = pv.product_id
LEFT JOIN product_thali t
    ON t.id = oi.thali_id
LEFT JOIN rating_rating r
    ON r.order_id = o.id
    AND r.user_id = o.customer_id
    AND (
        (oi.thali_id IS NOT NULL AND r.thali_id = oi.thali_id)
        OR (oi.variant_id IS NOT NULL AND r.product_id = p.id)
    )
LEFT JOIN LATERAL (
    SELECT
        string_agg(gi.group_str, '; ' ORDER BY gi.group_name) AS thali_components
    FROM (
        SELECT
            g.name AS group_name,
            format(
                '%s: %s',
                g.name,
                string_agg(p.title, ', ' ORDER BY p.title)
            ) AS group_str
        FROM order_orderitemthalioption opt
        JOIN product_thalicomponentoption tco
            ON tco.id = opt.option_id
        JOIN product_thalicomponentgroup g
            ON g.id = tco.group_id
        JOIN product_productvariant pv
            ON pv.id = tco.product_variant_id
        JOIN product_product p
            ON p.id = pv.product_id
        WHERE opt.order_item_id = oi.id
        GROUP BY tco.group_id, g.name
    ) gi
) tc ON TRUE
LEFT JOIN LATERAL (
    SELECT del.*
    FROM order_delivery del
    WHERE del.order_id = o.id
    ORDER BY del.created_at DESC
    LIMIT 1
) d ON TRUE;

-- Indexes for the access patterns M2/M3/M5 will actually use
CREATE UNIQUE INDEX IF NOT EXISTS ix_analytics_view_order_item
    ON ml.analytics_view (order_item_id);

CREATE INDEX IF NOT EXISTS ix_analytics_view_customer
    ON ml.analytics_view (customer_id);

CREATE INDEX IF NOT EXISTS ix_analytics_view_item
    ON ml.analytics_view (item_type, item_id);

CREATE INDEX IF NOT EXISTS ix_analytics_view_created_at
    ON ml.analytics_view (order_created_at);

CREATE INDEX IF NOT EXISTS ix_analytics_view_status
    ON ml.analytics_view (order_status);

-- Register it
INSERT INTO ml.artifact_registry (artifact_name, artifact_type, schema_name, description, source_milestone)
VALUES (
    'analytics_view',
    'materialized_view',
    'ml',
    'Denormalized order_item-grain view joining order, order_items, product/variant/thali, rating, and delivery. Base table for M1 order-summary text, M2 recommender, M3 forecasting, M5 NL-to-SQL agent.',
    'M0'
)
ON CONFLICT (artifact_name) DO UPDATE
    SET description = EXCLUDED.description,
        updated_at = now();

-- Refresh strategy: this view backs near-real-time agent queries (M5) and
-- nightly forecast jobs (M3/M7), so a plain REFRESH MATERIALIZED VIEW is
-- fine to start (acceptable staleness = your refresh schedule). If query
-- latency becomes a problem under concurrent reads, switch to
-- REFRESH MATERIALIZED VIEW CONCURRENTLY (requires the unique index above,
-- already created).
--
-- Suggested cron / n8n (M7) cadence: every 15-30 min during business hours,
-- or trigger on order status change via the event-triggered workflow.
--
-- Manual refresh:
-- REFRESH MATERIALIZED VIEW CONCURRENTLY ml.analytics_view;
