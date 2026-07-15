#!/usr/bin/env python3
"""
Milestone 1 — Retriever Module

Provides a semantic search function over the ingested menu embeddings.
Can be imported as a module or run from the command line.

Usage:
    python scripts/retriever.py "spicy cottage cheese curry"
    python scripts/retriever.py "traditional gujarati dessert"
"""

import sys
import argparse
from typing import TypedDict, List, Optional, Any, Dict
import psycopg2
from psycopg2.extras import RealDictCursor
from sentence_transformers import SentenceTransformer

DB_DSN = "postgresql://postgres:postgres@localhost/builder_hub?sslmode=require"
MODEL_NAME = "all-MiniLM-L6-v2"

# Cache the model to avoid reloading it on every function call when imported
_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model

class Result(TypedDict):
    item_type: str  # 'product', 'thali', or 'order'
    item_id: str
    name: Optional[str]
    description: Optional[str]
    price: Optional[float]
    text_content: Optional[str]
    similarity: float

def search_menu(query: str, k: int = 5) -> List[Result]:
    """
    Given a natural language query, embeds it and returns the top-k semantically
    similar menu items (products or thalis) with cosine similarity scores.
    """
    model = get_model()
    
    # 1. Generate the query vector
    query_vector = model.encode(query).tolist()
    query_vector_str = str(query_vector)
    
    # 2. Query the database using pgvector distance
    conn = psycopg2.connect(DB_DSN)
    results = []
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            # We use 1 - (embedding <=> query_vector) to get Cosine Similarity.
            # We join to product_product and product_thali to retrieve metadata.
            # We use DISTINCT ON for variants to get the lowest available price.
            cur.execute("""
                SELECT 
                    me.item_type,
                    me.item_id,
                    1 - (me.embedding <=> %s) AS similarity,
                    COALESCE(p.title, t.name) AS name,
                    COALESCE(p.description, '') AS description,
                    COALESCE(pv.price, t.price) AS price
                FROM ml.menu_embeddings me
                LEFT JOIN product_product p ON p.id = me.item_id AND me.item_type = 'product'
                LEFT JOIN (
                    SELECT DISTINCT ON (product_id) product_id, price 
                    FROM product_productvariant 
                    ORDER BY product_id, price ASC
                ) pv ON pv.product_id = p.id
                LEFT JOIN product_thali t ON t.id = me.item_id AND me.item_type = 'thali'
                ORDER BY me.embedding <=> %s
                LIMIT %s;
            """, (query_vector_str, query_vector_str, k))
            rows = cur.fetchall()
            
            # Format outputs
            for row in rows:
                results.append({
                    'item_type': row['item_type'],
                    'item_id': str(row['item_id']),
                    'name': row['name'],
                    'description': row['description'],
                    'price': float(row['price']) if row['price'] else None,
                    'similarity': float(row['similarity'])
                })
    finally:
        conn.close()
        
    return results

def search_orders(query: str, k: int = 5) -> List[Result]:
    """
    Given a natural language query, embeds it and returns the top-k semantically
    similar order summaries with cosine similarity scores.
    """
    model = get_model()
    
    # 1. Generate the query vector
    query_vector = model.encode(query).tolist()
    query_vector_str = str(query_vector)
    
    # 2. Query the database using pgvector distance
    conn = psycopg2.connect(DB_DSN)
    results = []
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT 
                    order_id,
                    text_content,
                    1 - (embedding <=> %s) AS similarity
                FROM ml.order_embeddings
                ORDER BY embedding <=> %s
                LIMIT %s;
            """, (query_vector_str, query_vector_str, k))
            rows = cur.fetchall()
            
            # Format outputs
            for row in rows:
                results.append({
                    'item_type': 'order',
                    'item_id': str(row['order_id']),
                    'name': None,
                    'description': None,
                    'price': None,
                    'text_content': row['text_content'],
                    'similarity': float(row['similarity'])
                })
    finally:
        conn.close()
        
    return results

def search(query: str, k: int = 5, search_type: str = 'menu') -> List[Result]:
    """
    Unified search function to find semantically similar menu items or order summaries.
    search_type: 'menu' (default) or 'order'.
    """
    if search_type == 'order':
        return search_orders(query, k=k)
    else:
        return search_menu(query, k=k)

def main():
    parser = argparse.ArgumentParser(description="Milestone 1 Semantic Search")
    parser.add_argument("query", help="The natural language search query")
    parser.add_argument("-k", type=int, default=5, help="Number of results to return (default: 5)")
    parser.add_argument("-t", "--type", choices=["menu", "order"], default="menu", help="Type of search to perform (default: menu)")
    args = parser.parse_args()
    
    print(f"Searching for: '{args.query}' (k={args.k}, type={args.type})...")
    results = search(args.query, k=args.k, search_type=args.type)
    
    print("\n--- Search Results ---")
    for i, res in enumerate(results, 1):
        if args.type == 'menu':
            print(f"{i}. [{res['item_type'].upper()}] {res['name']}")
            print(f"   Similarity: {res['similarity']:.4f} | Price: ₹{res['price']:.2f}")
            if res['description']:
                print(f"   Description: {res['description']}")
        else:
            print(f"{i}. [ORDER] ID: {res['item_id']}")
            print(f"   Similarity: {res['similarity']:.4f}")
            print(f"   Summary: {res['text_content']}")
        print()

if __name__ == "__main__":
    main()
