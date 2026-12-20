# Data Audit Report (Part A)

## Raw Dataset Overview
- **Shape:** 4080 rows x 21 columns
- **Exact Duplicate Rows:** 80

## Column Types and Missing Values
| Column | Dtype | Missing Count |
|---|---|---|
| order_id | object | 0 |
| customer_id | object | 0 |
| order_date | object | 0 |
| order_hour | int64 | 0 |
| city | object | 0 |
| city_tier | object | 0 |
| cuisine_category | object | 0 |
| membership_level | object | 0 |
| payment_mode | object | 0 |
| weather | object | 0 |
| items_count | int64 | 0 |
| order_value_inr | int64 | 0 |
| delivery_distance_km | float64 | 0 |
| promised_eta_min | int64 | 0 |
| actual_delivery_min | int64 | 0 |
| restaurant_rating | float64 | 169 |
| customer_age | float64 | 195 |
| customer_tenure_days | int64 | 0 |
| orders_last_90d | int64 | 0 |
| avg_order_value_inr | int64 | 0 |
| refund_requested | int64 | 0 |


## Numeric Summary Statistics (`df.describe()`)
|                      |   count |   mean |    std |   min |    25% |   50% |   75% |   max |
|:---------------------|--------:|-------:|-------:|------:|-------:|------:|------:|------:|
| order_hour           |    4080 |  17.28 |   3.78 |  10   |  14    |  18   |  20   |    23 |
| items_count          |    4080 |   3.59 |   1.58 |   1   |   2    |   3   |   5   |     9 |
| order_value_inr      |    4080 | 397.34 | 370.4  |  95   | 244.75 | 312   | 430   |  8874 |
| delivery_distance_km |    4080 |   4.13 |   2.37 |   0.4 |   2.4  |   3.7 |   5.4 |    14 |
| promised_eta_min     |    4080 |  36.51 |   9.92 |  15   |  29    |  35   |  42   |    80 |
| actual_delivery_min  |    4080 |  50.96 |  18.84 |  13   |  39    |  49   |  59   |   290 |
| restaurant_rating    |    3911 |   4.08 |   0.49 |   2.5 |   3.7  |   4.1 |   4.4 |     5 |
| customer_age         |    3885 |  40.8  |  13.89 |  18   |  28    |  41   |  53   |    65 |
| customer_tenure_days |    4080 | 557.57 | 293.42 |   3   | 417.75 | 588   | 755   |  1309 |
| orders_last_90d      |    4080 |  10.91 |   5.78 |   1   |   5    |  13   |  15   |    22 |
| avg_order_value_inr  |    4080 | 370.72 | 184.17 | 156   | 262    | 298.5 | 355   |   963 |
| refund_requested     |    4080 |   0.11 |   0.31 |   0   |   0    |   0   |   0   |     1 |

## Cleaning Choices and Justifications
- **Duplicates:** Dropped exact duplicate rows keeping the first occurrence (`4,080` -> `4,000` unique orders).
- **Date Parsing:** Converted `order_date` to a real datetime object using explicit format `%d-%m-%Y`.
- **Missing Values:** Filled missing `restaurant_rating` and `customer_age` with the **median** of each column. The median is robust against skewed distributions and extreme values, ensuring imputed rows stay realistic.
- **High-Value Orders (`is_high_value_order`):** Flagged `order_value_inr` outliers using the `1.5 * IQR` rule instead of deleting them. Deleting them would discard valid large/group orders and ~10% of the dataset (far more than the 8 injected extreme values), hurting real-world generalization.
- **Distance Bands (`distance_band`):** Manually chosen bin edges `[0, 3, 6, 10, 20]` with labels `0-3km`, `3-6km`, `6-10km`, and `10+km` cover the full range of `delivery_distance_km` with no missing values.
- **Ordinal Encoding (`membership_level_code`):** Mapped explicitly as `Basic = 0, Silver = 1, Gold = 2`. An alphabetical integer encoding (`Basic=0, Gold=1, Silver=2`) would be wrong because it destroys the true loyalty hierarchy by placing Gold between Basic and Silver.
- **Scaling Simplification:** Feature scaling is intentionally deferred to modelling (Part B) so the scaler is fitted only on the training split, keeping the test set honest. Note: computing cleaning medians and K-Means segmentation statistics across all rows is a known simplification by design.
