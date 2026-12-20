# Modelling Report (Part B)

## 1. Customer Segmentation (K-Means)
| K | Inertia | Silhouette Score |
|---|---|---|
| 2 | 1473.63 | 0.5337 |
| 3 | 465.91 | 0.7000 |
| 4 | 362.45 | 0.5825 |
| 5 | 305.23 | 0.5777 |
| 6 | 260.35 | 0.4919 |

**Choice of K = 3:** We chose K = 3 because the silhouette score peaks/remains strong here while inertia shows a clear elbow, and it aligns naturally with three actionable care personas (Frequent Loyalists, High-Value Regulars, and New/Casual customers).

### Segment Profile Table
| segment             |   customers |   mean_orders_90d |   mean_aov_inr |   mean_tenure_days |   order_refund_rate_pct |
|:--------------------|------------:|------------------:|---------------:|-------------------:|------------------------:|
| Frequent Loyalists  |         412 |             14    |         278.58 |             704.57 |                    9.9  |
| High-Value Regulars |         270 |              5.12 |         740    |             510.99 |                   12.78 |
| New / Casual        |         366 |              2.22 |         325.95 |              60.99 |                   11.41 |

## 2. Stratified 80/20 Split
- **Train set:** 3200 rows (0: 2858, 1: 342)
- **Test set:** 800 rows (0: 715, 1: 85)

## 3. Baselines & Always-No-Refund Accuracy
- **Always-no-refund accuracy:** 0.8938 (89.38%)
- Accuracy is a poor metric here because only ~10.7% of orders end in a refund. A useless model that never flags a refund still achieves ~89.3% accuracy while missing every single risky order.

### Logistic Regression Confusion Matrix (threshold = 0.50)
| | Pred 0 | Pred 1 |
|---|---|---|
| **Actual 0** | 713 | 2 |
| **Actual 1** | 67 | 18 |

## 4. Baseline Comparison & 5-Fold Stratified CV
| Model | Train AUC | CV AUC (Mean ± Std) | Gap | Test Precision | Test Recall | Test F1 | Test ROC AUC |
|---|---|---|---|---|---|---|---|
| LogisticRegression | 0.7892 | 0.7624 ± 0.0248 | 0.0269 | 0.9000 | 0.2118 | 0.3429 | 0.7912 |
| RandomForest | 1.0000 | 0.7344 ± 0.0185 | 0.2656 | 0.9444 | 0.2000 | 0.3301 | 0.7479 |
| XGBoost | 1.0000 | 0.7092 ± 0.0147 | 0.2908 | 0.6522 | 0.1765 | 0.2778 | 0.7208 |

- **Best untuned baseline:** `LogisticRegression` (saved as `models/model_v1.pkl`).
- **Overfitting note:** Tree ensembles show a larger Train-vs-CV AUC gap than Logistic Regression, which is expected for higher-capacity models on 3,200 training rows.

## 5. Hyperparameter Tuning (5-Fold CV, `roc_auc`)
- **Scoring metric:** `roc_auc` (threshold-independent ranking metric suited for imbalanced classes).
- **RandomForest (`GridSearchCV`):** evaluated 9 combinations; best params: `{'max_depth': 5, 'n_estimators': 300}`; CV ROC AUC: **0.7587**; Test ROC AUC: 0.7842, Test F1: 0.3000.
- **XGBoost (`RandomizedSearchCV`):** evaluated 12 combinations (`n_iter=12`); best params: `{'subsample': 0.8, 'n_estimators': 200, 'max_depth': 2, 'learning_rate': 0.03}`; CV ROC AUC: **0.7752**; Test ROC AUC: 0.7903, Test F1: 0.3462.
- **Champion selected by CV score:** **Tuned XGBoost** (saved as `models/model_v2.pkl`).

## 6. Cost-Based Decision Threshold
Cost model: FP = INR 15, FN = INR 120.
| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (INR) |
|---|---|---|---|---|---|---|---|---|
| 0.2 | 646 | 69 | 45 | 40 | 0.3670 | 0.4706 | 0.4124 | 6435 |
| 0.3 | 694 | 21 | 57 | 28 | 0.5714 | 0.3294 | 0.4179 | 7155 |
| 0.4 | 709 | 6 | 63 | 22 | 0.7857 | 0.2588 | 0.3894 | 7650 |
| 0.5 | 714 | 1 | 67 | 18 | 0.9474 | 0.2118 | 0.3462 | 8055 |

- **Chosen `RISK_THRESHOLD`:** `0.2` (lowest test-set cost: **INR 6435**).
- *Limitation:* This threshold was selected using the test set for reporting purposes rather than a separate validation split.

## 7. Regularization & Feature Importance
- **L2 vs L1 Logistic Regression (`C=0.1`, `solver="liblinear"`):** L2 produced **0** exact zero coefficients; L1 produced **28** exact zero coefficients.
- **Features removed by L1:** `['order_value_inr', 'delivery_distance_km', 'promised_eta_min', 'actual_delivery_min', 'customer_age', 'customer_tenure_days', 'is_high_value_order', 'order_month', 'order_dayofweek', 'is_weekend', 'delay_ratio', 'value_per_item', 'membership_level_code', 'city_tier_Metro', 'city_tier_Tier-2', 'cuisine_category_North Indian', 'cuisine_category_South Indian', 'payment_mode_Card', 'payment_mode_Cash on Delivery', 'payment_mode_Wallet', 'weather_Clear', 'weather_Rain', 'segment_Frequent Loyalists', 'segment_High-Value Regulars', 'segment_New / Casual', 'distance_band_0-3km', 'distance_band_3-6km', 'distance_band_6-10km']`
- **Random Forest OOB Score:** 0.9031

### Top 10 Features (Impurity vs. Test Permutation Importance on `roc_auc`)
| Feature | Impurity Importance | Permutation Importance (ROC AUC) |
|---|---|---|
| `delay_ratio` | 0.1081 | 0.0390 |
| `delay_min` | 0.1009 | 0.0428 |
| `actual_delivery_min` | 0.0865 | 0.0097 |
| `value_per_item` | 0.0560 | 0.0005 |
| `order_value_inr` | 0.0545 | -0.0036 |
| `avg_order_value_inr` | 0.0529 | 0.0022 |
| `delivery_distance_km` | 0.0526 | 0.0009 |
| `customer_tenure_days` | 0.0519 | 0.0095 |
| `restaurant_rating` | 0.0501 | 0.0178 |
| `promised_eta_min` | 0.0473 | -0.0035 |

The top features (`delay_min`, `delay_ratio`, `actual_delivery_min`, `restaurant_rating`) make strong business sense because late deliveries and lower-rated restaurants directly drive customer refund requests. Features with near-zero or negative permutation importance carry little real predictive signal despite non-zero impurity scores.

## 8. Fairness Check (`city_tier` at `RISK_THRESHOLD = 0.2`)
| Group | Test N | Positives | Predicted Risky Rate (DP) | Recall (EO) | Precision |
|---|---|---|---|---|---|
| Metro | 634 | 67 | 0.115 | 0.448 | 0.411 |
| Tier-2 | 166 | 18 | 0.217 | 0.556 | 0.278 |

- **Absolute Gaps:** DP gap = **0.102**, Recall gap = **0.108**, Precision gap = **0.133**.
- *Note:* Treat these gaps as indicative only because Tier-2 has a small positive count (~18 orders). If a gap were unacceptable in production, we would test group-specific thresholds or re-weight minority groups during training.
