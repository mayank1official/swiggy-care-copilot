# Model Registry

| Version | File | Training Data | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---|---|---|
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | LogisticRegression | Default baseline | 0.7912 | 0.3429 | 2026-12-20 |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | Tuned XGBoost | `{'subsample': 0.8, 'n_estimators': 200, 'max_depth': 2, 'learning_rate': 0.03}` | 0.7903 | 0.3462 | 2026-12-20 |
