#!/usr/bin/env python3
"""
Milestone 1 — Embeddings Ingestion Pipeline

Generates 384-dimensional dense vectors using sentence-transformers (all-MiniLM-L6-v2)
for menu items (products and thalis) and order summaries. Implements batching,
idempotency, and incremental updates.

Usage:
    # Embed menu and a default batch of 1000 orders
    python scripts/embedding_pipeline.py
    
    # Embed menu and all pending orders (can take some time)
    python scripts/embedding_pipeline.py --limit all
"""

import argparse
import sys
import psycopg2
from psycopg2.extras import execute_values, RealDictCursor
from sentence_transformers import SentenceTransformer

DB_DSN = "postgresql://postgres:postgres@localhost/builder_hub?sslmode=require"
MODEL_NAME = "all-MiniLM-L6-v2"

def connect_db():
    return psycopg2.connect(DB_DSN)

def embed_menu(model, conn):
    print("--- STEP 1: Processing Menu Embeddings ---")
    
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        # 1. Fetch active products
        cur.execute("""
            SELECT id, title, description 
            FROM product_product 
            WHERE is_active = true
        """)
        products = cur.fetchall()
        
        # 2. Fetch active thalis and their default components
        cur.execute("""
            SELECT 
                t.id, 
                t.name,
                string_agg(g.name || ': ' || p.title, '; ' ORDER BY g.name) AS default_components
            FROM product_thali t
            JOIN product_thalicomponentgroup g ON g.thali_id = t.id
            JOIN product_thalicomponentoption o ON o.group_id = g.id AND o.is_default = true
            JOIN product_productvariant pv ON pv.id = o.product_variant_id
            JOIN product_product p ON p.id = pv.product_id
            WHERE t.is_active = true
            GROUP BY t.id, t.name
        """)
        thalis = cur.fetchall()
        
    print(f"Fetched {len(products)} products and {len(thalis)} thalis.")
    
    # 3. Construct text inputs and prepare batch
    items_to_embed = []
    
    for row in products:
        pid = row['id']
        title = row['title']
        desc = row['description']
        text = f"Product: {title}. Description: {desc or ''}"
        items_to_embed.append(('product', pid, text))
        
    for row in thalis:
        tid = row['id']
        name = row['name']
        components = row['default_components']
        text = f"Thali: {name}. Components: {components or ''}"
        items_to_embed.append(('thali', tid, text))
        
    if not items_to_embed:
        print("No menu items found to embed.")
        return
        
    # 4. Generate embeddings
    texts = [item[2] for item in items_to_embed]
    print(f"Encoding {len(texts)} menu items...")
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)
    
    # 5. Insert/Upsert into ml.menu_embeddings
    insert_data = []
    for (item_type, item_id, text_content), emb in zip(items_to_embed, embeddings):
        emb_str = str(emb.tolist())
        insert_data.append((item_type, item_id, text_content, emb_str))
        
    with conn.cursor() as cur:
        execute_values(cur, """
            INSERT INTO ml.menu_embeddings (item_type, item_id, text_content, embedding)
            VALUES %s
            ON CONFLICT (item_type, item_id) 
            DO UPDATE SET 
                text_content = EXCLUDED.text_content,
                embedding = EXCLUDED.embedding,
                updated_at = NOW();
        """, insert_data)
        
    conn.commit()
    print(f"Successfully upserted {len(insert_data)} menu embeddings.")


def embed_orders(model, conn, limit=1000):
    print("--- STEP 2: Processing Order Embeddings ---")
    
    # 1. Identify order IDs that lack embeddings (incremental ingest)
    query_unembedded = """
        SELECT DISTINCT o.order_id, o.order_created_at
        FROM ml.analytics_view o
        LEFT JOIN ml.order_embeddings oe ON oe.order_id = o.order_id
        WHERE oe.order_id IS NULL
        ORDER BY o.order_created_at DESC
    """
    if limit is not None:
        query_unembedded += f" LIMIT {limit}"
        
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(query_unembedded)
        unembedded_orders = cur.fetchall()
        
    total_unembedded = len(unembedded_orders)
    if total_unembedded == 0:
        print("All orders are already embedded! Nothing to do.")
        return
        
    print(f"Found {total_unembedded} orders that need embeddings.")
    order_ids = [row['order_id'] for row in unembedded_orders]
    
    # 2. Fetch order items for these order IDs in bulk
    print("Fetching order details from analytics view...")
    # Chunk order IDs to prevent massive query lengths
    chunk_size = 500
    all_rows = []
    
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        for i in range(0, len(order_ids), chunk_size):
            chunk = order_ids[i:i + chunk_size]
            cur.execute("""
                SELECT 
                    order_id,
                    meal_slot_name,
                    special_instructions,
                    item_label,
                    quantity,
                    item_type,
                    thali_components,
                    product_description
                FROM ml.analytics_view
                WHERE order_id IN %s
            """, (tuple(chunk),))
            all_rows.extend(cur.fetchall())
            
    # Group rows by order_id
    from collections import defaultdict
    order_groups = defaultdict(list)
    for row in all_rows:
        order_groups[row['order_id']].append(row)
        
    # 3. Construct text summaries (adapted from order_summery.py)
    orders_to_embed = []
    for oid in order_ids:
        rows = order_groups[oid]
        if not rows:
            continue
            
        meal_slot = rows[0]['meal_slot_name']
        special_instructions = rows[0]['special_instructions']
        
        item_summaries = []
        for row in rows:
            qty = row['quantity']
            label = row['item_label']
            item_type = row['item_type']
            
            details = []
            if item_type == 'thali' and row['thali_components']:
                details.append(row['thali_components'])
            elif item_type == 'variant' and row['product_description']:
                details.append(row['product_description'])
                
            if details:
                item_summaries.append(f"{qty}x {label} ({', '.join(details)})")
            else:
                item_summaries.append(f"{qty}x {label}")
                
        items_str = ", ".join(item_summaries)
        
        summary_parts = []
        if meal_slot:
            summary_parts.append(f"Scheduled for {meal_slot} delivery")
        else:
            summary_parts.append("Delivery")
            
        summary_parts.append(f"Items: {items_str}")
        if special_instructions and special_instructions.strip():
            summary_parts.append(f"Special instructions: {special_instructions.strip()}")
            
        text_summary = ". ".join(summary_parts)
        orders_to_embed.append((oid, text_summary))
        
    # 4. Generate embeddings in batches
    texts = [item[1] for item in orders_to_embed]
    print(f"Encoding {len(texts)} orders (batch size 128)...")
    embeddings = model.encode(texts, batch_size=128, show_progress_bar=True)
    
    # 5. Bulk insert/upsert into ml.order_embeddings
    insert_data = []
    for (oid, text_summary), emb in zip(orders_to_embed, embeddings):
        emb_str = str(emb.tolist())
        insert_data.append((oid, text_summary, emb_str))
        
    print(f"Saving {len(insert_data)} order embeddings to DB...")
    with conn.cursor() as cur:
        execute_values(cur, """
            INSERT INTO ml.order_embeddings (order_id, text_content, embedding)
            VALUES %s
            ON CONFLICT (order_id)
            DO UPDATE SET
                text_content = EXCLUDED.text_content,
                embedding = EXCLUDED.embedding,
                updated_at = NOW();
        """, insert_data)
        
    conn.commit()
    print("Successfully ingested order embeddings!")


def main():
    parser = argparse.ArgumentParser(description="Milestone 1 Embedding Pipeline")
    parser.add_argument(
        "--limit",
        default="1000",
        help="Number of orders to process (integer, or 'all'). Default is 1000."
    )
    args = parser.parse_args()
    
    if args.limit.lower() == 'all':
        limit = None
    else:
        try:
            limit = int(args.limit)
        except ValueError:
            print("Error: --limit must be an integer or 'all'.")
            sys.exit(1)
            
    print(f"Loading embedding model '{MODEL_NAME}'...")
    model = SentenceTransformer(MODEL_NAME)
    
    conn = connect_db()
    try:
        embed_menu(model, conn)
        embed_orders(model, conn, limit=limit)
    finally:
        conn.close()

if __name__ == "__main__":
    main()
