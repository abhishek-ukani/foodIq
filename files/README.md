# Milestone 0 — Foundations & Data Prep

## What's here

```
foodiq_m0/
├── docs/
│   └── ERD.md                     # mermaid ERD + confirmed schema + GAPS table
├── sql/
│   ├── 001_create_ml_schema.sql   # ml schema + artifact_registry
│   └── 002_analytics_view.sql     # ml.analytics_view (materialized)
└── scripts/
    └── data_quality_report.py     # pandas/SQLAlchemy quality checks -> markdown
```

## Before you run anything

1. **Verify table names.** `002_analytics_view.sql` assumes Django's default
   naming convention (`public` schema, `<app_label>_<model>`, e.g.
   `order_orderitems`, `product_productvariant`, `auth_user`). Run `\dt` on
   your actual DB and fix any mismatches — especially `auth_user`, since a
   custom `User` model in an app literally named `auth` is a slightly
   unusual setup and worth double-checking.
2. **Resolve the GAPS in `docs/ERD.md`.** `WishlistItem` and `Inventory`
   don't exist in the schema you shared, and `Category`/`Brand`/`UserAddress`
   are referenced but not modeled. If you have those apps' `models.py`,
   send them and I'll fold them in properly. Until then, anything depending
   on inventory/wishlist data is blocked.

## Run order

```bash
pip install pandas sqlalchemy psycopg2-binary tabulate

psql "$DSN" -f sql/001_create_ml_schema.sql
psql "$DSN" -f sql/002_analytics_view.sql

python scripts/data_quality_report.py --dsn "$DSN" --out data_quality_report.md
```

`data_quality_report.md` is intentionally **not** meant for the portfolio
repo (per the project plan) — keep it local/gitignored.

## What this unblocks

- **M1 (embeddings):** `ml.analytics_view` gives you `item_label`,
  `item_type`, `quantity`, `meal_slot_name` per order item — the raw
  material for the synthetic "order summary" text strings.
- **M2 (recommender):** `customer_id` × `item_id` × `quantity`/`rating_value`
  is the interaction matrix, already deduplicated to order_item grain.
- **M3 (forecasting):** group by `item_id`, `date_trunc('day', order_created_at)`
  for the daily/weekly demand series.
- **M5 (NL-to-SQL agent):** point it at `ml.analytics_view` instead of the
  transactional tables — one wide, documented table is much safer to expose
  to an LLM-generated query than the full normalized schema.

## Open question before M1

You mentioned 200k+ orders / 6 years of synthetic data — is the
**order summary text** for embeddings (e.g. "2x Paneer Thali, medium spice,
evening delivery") something that already exists in `special_instructions`
or similar, or does it need to be synthesized from `ml.analytics_view`
columns (item_label + quantity + meal_slot + thali component options)? That
changes whether M1 starts with a generation script or goes straight to
embedding.
