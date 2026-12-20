# Exploratory Data Analysis Findings (Part A)

## (a) Five-Number Summary
| Column | Min | Q1 | Median | Q3 | Max |
|---|---|---|---|---|---|
| order_value_inr | 95.00 | 245.00 | 311.00 | 429.00 | 8874.00 |
| delivery_distance_km | 0.40 | 2.40 | 3.70 | 5.40 | 14.00 |
| actual_delivery_min | 13.00 | 39.00 | 49.00 | 59.00 | 290.00 |
| restaurant_rating | 2.50 | 3.80 | 4.10 | 4.40 | 5.00 |

**Most Skewed Column:** `order_value_inr` (absolute skewness = 12.59) is the most skewed because of the right-tail injected extreme values (up to ~9,000 INR) pulling the maximum far above Q3 and the median.

## (b) Outlier Counts (1.5 x IQR Rule)
| Column | Lower Fence | Upper Fence | Outlier Count |
|---|---|---|---|
| order_value_inr | -31.00 | 705.00 | 410 |
| delivery_distance_km | -2.10 | 9.90 | 105 |
| actual_delivery_min | 9.00 | 89.00 | 105 |
| restaurant_rating | 2.90 | 5.30 | 23 |

## (c) Correlation with `refund_requested` (Sorted by Absolute Value)
| Feature | Correlation with `refund_requested` |
|---|---|
| actual_delivery_min | 0.3323 |
| restaurant_rating | -0.1200 |
| order_hour | 0.0784 |
| items_count | 0.0503 |
| avg_order_value_inr | 0.0366 |
| orders_last_90d | -0.0364 |
| customer_tenure_days | -0.0175 |
| delivery_distance_km | 0.0161 |
| promised_eta_min | 0.0143 |
| customer_age | -0.0072 |
| order_value_inr | 0.0032 |


## (d) Refund Rate by Group
### By `city_tier`
| city_tier | Refund Rate (%) |
|---|---|
| Metro | 10.05% |
| Tier-2 | 13.10% |

### By `payment_mode`
| payment_mode | Refund Rate (%) |
|---|---|
| Card | 10.77% |
| Cash on Delivery | 12.10% |
| UPI | 10.06% |
| Wallet | 11.33% |

### By `weather`
| weather | Refund Rate (%) |
|---|---|
| Clear | 9.72% |
| Rain | 14.68% |

