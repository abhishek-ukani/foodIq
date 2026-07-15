#!/usr/bin/env python3
"""
Milestone 2 — Collaborative Filtering Recommender

Trains a memory-based User-Item Cosine Similarity Collaborative Filtering model
on transactional data up to the temporal split date (2027-04-26).
"""

import sys
import uuid
import psycopg2
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

DB_DSN = "postgresql://postgres:postgres@localhost/builder_hub?sslmode=require"
CUTOFF_DATE = "2027-04-26 00:00:00"

class CollaborativeRecommender:
    def __init__(self, top_n_neighbors=10):
        self.top_n_neighbors = top_n_neighbors
        self.user_item_matrix = None
        self.user_similarity_df = None
        
    def fit(self, interactions_df: pd.DataFrame):
        """
        Builds the user-item interaction matrix and calculates user similarities.
        interactions_df: DataFrame with columns ['customer_id', 'item_id', 'order_count']
        """
        # Pivot interactions into a matrix (Users x Items)
        self.user_item_matrix = interactions_df.pivot(
            index='customer_id', 
            columns='item_id', 
            values='order_count'
        ).fillna(0)
        # Calculate Cosine Similarity between user row vectors
        print(f"CF Model trained successfully. Matrix dimensions: {self.user_item_matrix.shape}")
        sim_matrix = cosine_similarity(self.user_item_matrix)
        
        # Save as a DataFrame for easy indexing and lookup
        self.user_similarity_df = pd.DataFrame(
            sim_matrix, 
            index=self.user_item_matrix.index, 
            columns=self.user_item_matrix.index
        )
        print("self.user_item_matrix:::",self.user_similarity_df)
        print(f"CF Model trained successfully. Matrix dimensions: {self.user_item_matrix.shape}")

        
    def recommend(self, user_id, k=5) -> list[tuple[str, float]]:
        """
        Recommends top-k items for user_id. Excludes items they have already ordered.
        Returns a list of tuples: (item_id, predicted_score)
        """
        if user_id not in self.user_item_matrix.index:
            # Handle cold-start users (no training data)
            return []
            
        # Get similarities of all other users to this target user
        similarities = self.user_similarity_df[user_id].drop(user_id)
        
        # Find the top N closest neighbors
        top_neighbors = similarities.nlargest(self.top_n_neighbors)
        
        # Find items already ordered by the target user in the training set
        user_history = self.user_item_matrix.loc[user_id]
        already_ordered = user_history[user_history > 0].index
        
        # Find candidate items (all items minus those already ordered)
        candidate_items = self.user_item_matrix.columns.difference(already_ordered)
        
        scores = {}
        for item in candidate_items:
            # Get the interaction counts for this item from our top neighbors
            neighbor_interactions = self.user_item_matrix.loc[top_neighbors.index, item]
            
            # Predict rating/preference score as weighted sum of interactions
            sim_sum = top_neighbors.sum()
            if sim_sum > 0:
                weighted_sum = np.dot(top_neighbors.values, neighbor_interactions.values)
                scores[item] = weighted_sum / sim_sum
            else:
                scores[item] = 0.0
                
        # Sort items descending by score and return top k
        recommended = sorted(
            [(item_id, score) for item_id, score in scores.items() if score > 0], 
            key=lambda x: x[1], 
            reverse=True
        )[:k]
        
        return recommended


class ContentBasedRecommender:
    def __init__(self):
        self.menu_embeddings = {}
        
    def fit(self, conn):
        """Loads all menu embeddings from Postgres into memory."""
        self.menu_embeddings = {}
        with conn.cursor() as cur:
            cur.execute("SELECT item_id::text, embedding::text FROM ml.menu_embeddings")
            for item_id, emb_str in cur.fetchall():
                # Parse string '[0.1, 0.2, ...]' into numpy array
                self.menu_embeddings[item_id] = np.array([float(x) for x in emb_str.strip('[]').split(',')])
        print(f"Content-based model trained. Loaded {len(self.menu_embeddings)} item embeddings.")

    def recommend(self, user_id, user_history_df, k=5) -> list[tuple[str, float]]:
        """
        Creates a weighted user profile vector, compares it against candidate 
        item embeddings using cosine similarity, and returns the top k.
        """
        # 1. Fetch user history & order counts
        user_history = user_history_df[user_history_df['customer_id'] == user_id]
        if user_history.empty:
            return []  # Cold-start user
            
        # 2. Compute the weighted average vector (User Profile Vector)
        weighted_vectors = []
        total_weights = 0
        already_ordered = set()
        
        for _, row in user_history.iterrows():
            item_id = row['item_id']
            count = row['order_count']
            already_ordered.add(item_id)
            
            if item_id in self.menu_embeddings:
                weighted_vectors.append(self.menu_embeddings[item_id] * count)
                total_weights += count
                
        if total_weights == 0:
            return []  # None of the ordered items have embeddings
            
        user_profile = sum(weighted_vectors) / total_weights
        
        # 3. Calculate Cosine Similarity to all other items (candidates)
        scores = {}
        for item_id, item_vector in self.menu_embeddings.items():
            if item_id in already_ordered:
                continue  # Skip items already ordered
                
            # Cosine similarity math: dot(A, B) / (norm(A) * norm(B))
            dot_product = np.dot(user_profile, item_vector)
            norm_profile = np.linalg.norm(user_profile)
            norm_item = np.linalg.norm(item_vector)
            
            if norm_profile > 0 and norm_item > 0:
                similarity = dot_product / (norm_profile * norm_item)
                scores[item_id] = similarity
            else:
                scores[item_id] = 0.0
                
        # 4. Sort and return top k
        recommended = sorted(
            [(item_id, score) for item_id, score in scores.items() if score > 0],
            key=lambda x: x[1],
            reverse=True
        )[:k]
        
        return recommended


class HybridRecommender:
    def __init__(self, cf_recommender, content_recommender, alpha=0.7):
        self.cf_recommender = cf_recommender
        self.content_recommender = content_recommender
        self.alpha = alpha
        
    def recommend(self, user_id, user_history_df, k=5) -> list[tuple[str, float]]:
        """
        Retrieves raw scores from both models, applies Min-Max normalization,
        and computes the blended hybrid score: alpha * CF + (1 - alpha) * Content.
        """
        # Fetch all candidate scores
        cf_recs = self.cf_recommender.recommend(user_id, k=None)
        content_recs = self.content_recommender.recommend(user_id, user_history_df, k=None)
        
        if not cf_recs and not content_recs:
            return []
            
        cf_dict = dict(cf_recs)
        content_dict = dict(content_recs)
        
        # Candidate set is the union of recommendations
        all_candidates = set(cf_dict.keys()).union(set(content_dict.keys()))
        
        # Normalize scores to [0.0, 1.0] range
        def normalize(scores_dict):
            if not scores_dict:
                return {}
            vals = list(scores_dict.values())
            min_val, max_val = min(vals), max(vals)
            val_range = max_val - min_val
            if val_range == 0:
                return {item: 1.0 for item in scores_dict}
            return {item: (val - min_val) / val_range for item, val in scores_dict.items()}
            
        norm_cf = normalize(cf_dict)
        norm_content = normalize(content_dict)
        
        # Calculate hybrid score
        hybrid_scores = {}
        for item_id in all_candidates:
            cf_val = norm_cf.get(item_id, 0.0)
            content_val = norm_content.get(item_id, 0.0)
            
            hybrid_scores[item_id] = self.alpha * cf_val + (1.0 - self.alpha) * content_val
            
        # Sort by score descending and slice
        recommended = sorted(
            [(item_id, score) for item_id, score in hybrid_scores.items() if score > 0],
            key=lambda x: x[1],
            reverse=True
        )[:k]
        
        return recommended


def load_interactions_from_db():
    print(f"Loading training interactions (orders before {CUTOFF_DATE}) from database...")
    conn = psycopg2.connect(DB_DSN)
    try:
        # Group by COALESCE(product_id, item_id) to aggregate at the product level
        query = """
            SELECT 
                customer_id::text, 
                COALESCE(product_id, item_id)::text AS item_id, 
                COUNT(*) AS order_count
            FROM ml.analytics_view
            WHERE order_created_at < %s
            GROUP BY customer_id, COALESCE(product_id, item_id);
        """
        df = pd.read_sql(query, conn, params=(CUTOFF_DATE,))
    finally:
        conn.close()
    return df


def get_item_names(item_ids):
    """Utility to map item UUIDs to human-readable names."""
    if not item_ids:
        return {}
    conn = psycopg2.connect(DB_DSN)
    names = {}
    try:
        with conn.cursor() as cur:
            # Since item_ids are now parent product/thali IDs, look up in product_product
            cur.execute("""
                SELECT id::text, title FROM product_product WHERE id::text IN %s
            """, (tuple(item_ids),))
            for iid, title in cur.fetchall():
                names[iid] = title
                
            # Look up in product_thali
            cur.execute("""
                SELECT id::text, name FROM product_thali WHERE id::text IN %s
            """, (tuple(item_ids),))
            for iid, name in cur.fetchall():
                names[iid] = name
    finally:
        conn.close()
    return names


def main():
    # 1. Load data
    df = load_interactions_from_db()
    
    # 2. Train Collaborative Filtering model
    cf_recommender = CollaborativeRecommender(top_n_neighbors=10)
    cf_recommender.fit(df)
    
    # 3. Train Content-Based model
    conn = psycopg2.connect(DB_DSN)
    content_recommender = ContentBasedRecommender()
    try:
        content_recommender.fit(conn)
    finally:
        conn.close()
        
    # 4. Initialize Hybrid model (alpha = 0.7 CF, 0.3 Content)
    hybrid_recommender = HybridRecommender(cf_recommender, content_recommender, alpha=0.7)
    
    # 5. Pick a sample user who has some active history (e.g. has ordered >= 5 items)
    user_counts = df.groupby('customer_id')['item_id'].count()
    active_users = user_counts[user_counts >= 5].index.tolist()
    
    if not active_users:
        print("No users with >= 5 orders found. Selecting first user instead.")
        sample_user_id = df['customer_id'].iloc[0]
    else:
        sample_user_id = active_users[0]
        
    print(f"\n--- Testing Recommendations for Sample User: {sample_user_id} ---")
    
    # 6. Print the user's order history
    user_history = df[df['customer_id'] == sample_user_id]
    item_ids_in_history = user_history['item_id'].tolist()
    item_names = get_item_names(item_ids_in_history)
    
    print("\nUser's Order History (Training Set):")
    for _, row in user_history.iterrows():
        name = item_names.get(row['item_id'], "Unknown Item")
        print(f"  - {name:<30} (Ordered {int(row['order_count'])} times)")
        
    # 7. Generate Collaborative Filtering Recommendations
    cf_recs = cf_recommender.recommend(sample_user_id, k=5)
    cf_ids = [item_id for item_id, _ in cf_recs]
    cf_names = get_item_names(cf_ids)
    
    print("\nTop 5 Collaborative Filtering Recommendations:")
    if not cf_recs:
        print("  No recommendations generated.")
    else:
        for item_id, score in cf_recs:
            name = cf_names.get(item_id, "Unknown Item")
            print(f"  - {name:<30} (Predicted score: {score:.4f})")
            
    # 8. Generate Content-Based Recommendations
    content_recs = content_recommender.recommend(sample_user_id, df, k=5)
    content_ids = [item_id for item_id, _ in content_recs]
    content_names = get_item_names(content_ids)
    
    print("\nTop 5 Content-Based Recommendations (Embedding Similarity):")
    if not content_recs:
        print("  No recommendations generated.")
    else:
        for item_id, similarity in content_recs:
            name = content_names.get(item_id, "Unknown Item")
            print(f"  - {name:<30} (Similarity score: {similarity:.4f})")
            
    # 9. Generate Hybrid Recommendations
    hybrid_recs = hybrid_recommender.recommend(sample_user_id, df, k=5)
    hybrid_ids = [item_id for item_id, _ in hybrid_recs]
    hybrid_names = get_item_names(hybrid_ids)
    
    print("\nTop 5 Hybrid Recommendations (0.7 CF + 0.3 Content):")
    if not hybrid_recs:
        print("  No recommendations generated.")
    else:
        for item_id, score in hybrid_recs:
            name = hybrid_names.get(item_id, "Unknown Item")
            print(f"  - {name:<30} (Blended score: {score:.4f})")
            
if __name__ == "__main__":
    main()
