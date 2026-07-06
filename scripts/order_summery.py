import uuid
import psycopg2
from psycopg2.extras import RealDictCursor

conn = psycopg2.connect('postgresql://postgres:postgres@localhost/builder_hub?sslmode=require')

def generate_order_summary(order_id: uuid.UUID, conn) -> str:
    """
    Generates a single, denormalized text summary of an order for embeddings,
    combining items, customizations (thali components / product descriptions),
    and delivery details.
    """
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("""
            SELECT 
                meal_slot_name,
                special_instructions,
                item_label,
                quantity,
                item_type,
                thali_components,
                product_description
            FROM ml.analytics_view
            WHERE order_id = %s
        """, (str(order_id),))
        rows = cur.fetchall()
        
    if not rows:
        return ""
        
    # Order-level info (same across all rows)
    meal_slot = rows[0]['meal_slot_name']
    special_instructions = rows[0]['special_instructions']
    
    # Process items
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
        
    return ". ".join(summary_parts)

if __name__ == "__main__":
    # Sample Order IDs to test
    sample_order_ids = [
        uuid.UUID("ad312b9d-bc64-4e0a-80f6-23df4c05d9a7"), # Thali order
        uuid.UUID("edea8bc9-3a3d-4755-a254-2039a6f9aad5")  # Multi-item variant order
    ]
    
    try:
        for oid in sample_order_ids:
            summary = generate_order_summary(oid, conn)
            print(f"Order ID: {oid}")
            print(f"Summary: {summary}\n")
    finally:
        conn.close()