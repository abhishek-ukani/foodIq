# builder-hub — Entity Relationship Diagram (Milestone 0)

Generated from the actual `models.py` files supplied for the `order`, `product`,
`rating`, and `auth` apps. Anything not present in the supplied schema is
marked **GAP** below instead of being invented.

```mermaid
erDiagram
    USER ||--o{ ORDER : places
    USER ||--o{ RATING : writes

    ORDER ||--|{ ORDER_ITEMS : contains
    ORDER ||--o{ RETURN : has
    ORDER ||--o{ DELIVERY : has
    ORDER ||--o{ RATING : receives
    ORDER }o--|| MEAL_SLOT : scheduled_for
    ORDER }o--|| USER_ADDRESS : ships_to

    ORDER_ITEMS }o--|| PRODUCT_VARIANT : references
    ORDER_ITEMS }o--|| THALI : references
    ORDER_ITEMS ||--o{ ORDER_ITEM_THALI_OPTION : customized_by

    ORDER_ITEM_THALI_OPTION }o--|| THALI_COMPONENT_OPTION : selects

    RETURN ||--|{ RETURN_ITEM : contains
    RETURN_ITEM }o--|| PRODUCT_VARIANT : references

    PRODUCT ||--|{ PRODUCT_VARIANT : has
    PRODUCT }o--|| CATEGORY : belongs_to
    PRODUCT ||--o{ PRODUCT_MEDIA : has
    PRODUCT_VARIANT ||--o{ PRODUCT_MEDIA : has
    PRODUCT_VARIANT ||--o{ VARIANT_ATTRIBUTE_VALUE : has

    ATTRIBUTE ||--|{ ATTRIBUTE_VALUE : has
    ATTRIBUTE_VALUE ||--o{ VARIANT_ATTRIBUTE_VALUE : used_in

    THALI ||--|{ THALI_COMPONENT_GROUP : has
    THALI_COMPONENT_GROUP ||--|{ THALI_COMPONENT_OPTION : has
    THALI_COMPONENT_OPTION }o--|| PRODUCT_VARIANT : maps_to

    PRODUCT ||--o{ RATING : receives
    THALI ||--o{ RATING : receives

    ORDER {
        uuid id PK
        uuid customer_id FK
        string order_number UK
        string status
        string payment_status
        decimal subtotal
        decimal tax_amount
        decimal shipping_charge
        decimal discount_amount
        decimal grand_total
        uuid meal_slot_id FK
        datetime scheduled_delivery_time
        uuid delivery_address_id FK
        text special_instructions
        datetime created_at
    }

    ORDER_ITEMS {
        uuid id PK
        uuid order_id FK
        uuid variant_id FK "nullable"
        uuid thali_id FK "nullable"
        smallint quantity
        decimal unit_price
        decimal total_price
    }

    ORDER_ITEM_THALI_OPTION {
        uuid id PK
        uuid order_item_id FK
        uuid option_id FK
    }

    PRODUCT {
        uuid id PK
        uuid category_id FK
        string title UK
        text sort_description
        text description
        string slug UK
        bool is_active
        string product_type "single | component | thali"
    }

    PRODUCT_VARIANT {
        uuid id PK
        uuid product_id FK
        string stock_status
        string sku UK
        string barcode
        decimal price
        decimal compare_price
        decimal cost_price
        bool is_active
        string quantity_type
        smallint quantity
        bool is_thali_component
    }

    THALI {
        uuid id PK
        string name UK
        bool is_active
        decimal price
        decimal compare_price
        decimal cost_price
    }

    THALI_COMPONENT_GROUP {
        uuid id PK
        uuid thali_id FK
        string name
        smallint min_selections
        smallint max_selections
        bool is_required
    }

    THALI_COMPONENT_OPTION {
        uuid id PK
        uuid group_id FK
        uuid product_variant_id FK
        decimal extra_charge
        bool is_default
    }

    MEAL_SLOT {
        uuid id PK
        string name
        time start_time
        time end_time
        time cutoff_time
        bool is_active
    }

    RATING {
        uuid id PK
        uuid product_id FK "nullable"
        uuid thali_id FK "nullable"
        uuid user_id FK
        smallint rating
        text review
        uuid order_id FK "nullable"
    }

    RETURN {
        uuid id PK
        uuid order_id FK
        string status
        text reason
        decimal refund_amount
    }

    RETURN_ITEM {
        uuid id PK
        uuid return_id FK
        uuid variant_id FK
        smallint quantity
        string condition_type
    }

    DELIVERY {
        uuid id PK
        uuid order_id FK
        string status
        string delivery_type
        string tracking_number UK
        decimal distance
        datetime estimated_delivery_at
        datetime actual_delivery_at
    }

    USER {
        uuid id PK
        string username UK
        string user_type "CUSTOMER | FARMER | STAFF"
        bool is_email_verified
    }
```

## Confirmed from supplied schema
- `order` app: `Order`, `OrderItems`, `OrderItemThaliOption`, `Return`, `ReturnItem`, `Delivery`
- `product` app: `Product`, `ProductVariant`, `Thali`, `ThaliComponentGroup`, `ThaliComponentOption`, `ProductMedia`, `Attribute`, `AttributeValue`, `VariantAttributeValue`, `MealSlot`
- `rating` app: `Rating`
- `auth` app: `User`

## GAPS — referenced in the project plan or in `models.py` imports, but not in the supplied schema
These are **not** invented below; the analytics view and quality script either skip
them or mark them as `TODO` until you share the real columns.

| Name | Where referenced | Status |
|---|---|---|
| `UserAddress` | `Order.delivery_address` FK target | imported, not shown — assumed to exist with at least an `id` PK |
| `Category` | `Product.category` FK target | imported, not shown — assumed `id`, `name` |
| `Brand` | imported in product `models.py` but unused on any visible field | not modeled here |
| `WishlistItem` | mentioned in `AI_Project_Plan_FoodIQ.md` Milestone 0 task list | **not in schema** — excluded from analytics view |
| `Inventory` | mentioned in `AI_Project_Plan_FoodIQ.md` Milestone 0 task list | **not in schema** — `ProductVariant.stock_status`/`quantity` look like the closest current substitute, but that's a guess, not a fact |

If you have the `product/brand`, `user`, and `category` apps' `models.py`, send them over and I'll fold them into the ERD and the analytics view properly instead of treating them as opaque FKs.
