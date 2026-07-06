# FoodIQ — Data Quality Report (Milestone 0)

_Generated: 2026-07-03T07:27:40.854350Z_

Internal diagnostic only — not part of the portfolio repo.

## Summary

| Check | Status |
|---|---|
| Null critical fields | PASS |
| Duplicate order_number | PASS |
| Duplicate order_items rows (same order+variant) | PASS |
| Outlier order values | **FAIL** |
| Ratings coverage on delivered orders | PASS |
| order_items price consistency (quantity * unit_price = total_price) | PASS |
| Orphaned order_items | PASS |

## Details

### Null critical fields

Found 0 null(s) across critical fields checked.

### Duplicate order_number

Found 0 order_number value(s) appearing more than once.

### Duplicate order_items rows (same order+variant)

Found 0 (order, variant) pair(s) split across multiple rows -- should be impossible given the unique_order_variant constraint, investigate if non-empty.

### Outlier order values

mean=646.32, std=672.99. Found 1389 order(s) with |z| > 4.0 or non-positive grand_total on a non-cancelled/failed/refunded order.

| order_number   | status    |   grand_total |   z_score |
|:---------------|:----------|--------------:|----------:|
| AH240726928    | DELIVERED |       6436.5  |   8.60363 |
| RA2605104952   | DELIVERED |       6394.5  |   8.54122 |
| JA2604218255   | DELIVERED |       6310.5  |   8.4164  |
| AN2407063627   | DELIVERED |       6289.5  |   8.3852  |
| AN2401299903   | DELIVERED |       6111    |   8.11996 |
| GA2408145207   | DELIVERED |       5985    |   7.93274 |
| VA2111059771   | DELIVERED |       5948.25 |   7.87813 |
| RA2501078006   | DELIVERED |       5943    |   7.87033 |
| AH2510247967   | DELIVERED |       5869.5  |   7.76112 |
| AH2506115417   | DELIVERED |       5832.75 |   7.70651 |
| GA2501286509   | DELIVERED |       5796    |   7.65191 |
| JA2411125314   | DELIVERED |       5717.25 |   7.53489 |
| GA2104269757   | DELIVERED |       5712    |   7.52709 |
| GA2406011410   | DELIVERED |       5712    |   7.52709 |
| AH2210049984   | DELIVERED |       5670    |   7.46468 |
| BH2308257595   | DELIVERED |       5659.5  |   7.44908 |
| JA2306265576   | DELIVERED |       5607    |   7.37107 |
| VA2108275256   | DELIVERED |       5601.75 |   7.36327 |
| RA2409011012   | DELIVERED |       5575.5  |   7.32427 |
| BH2508245706   | DELIVERED |       5523    |   7.24626 |

_...and 1369 more rows._

### Ratings coverage on delivered orders

286213/339348 delivered orders (84.3%) have at least one rating. Low coverage means M2's collaborative-filtering signal is sparse -- plan to lean more heavily on implicit signals (order counts/recency) in the hybrid blend if coverage is under ~20-30%.

### order_items price consistency (quantity * unit_price = total_price)

Found 0 order_items row(s) where total_price != quantity * unit_price.

### Orphaned order_items

Found 0 order_items row(s) with no matching order.