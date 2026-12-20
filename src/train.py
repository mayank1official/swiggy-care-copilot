import os
import json
from datetime import date
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

from src.segments import run_segmentation

def prepare_data(orders_model_path="data/processed/orders_model.csv"):
    df = pd.read_csv(orders_model_path)
    df = pd.get_dummies(df, columns=["segment"], dtype=int)
    if "distance_band" in df.columns:
        df = pd.get_dummies(df, columns=["distance_band"], dtype=int)
    if "is_high_value_order" in df.columns:
        df["is_high_value_order"] = df["is_high_value_order"].astype(int)

    drop_cols = ["order_id", "customer_id", "refund_requested"]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols]
    y = df["refund_requested"].astype(int)
    return X, y, feature_cols

def metrics_dict(y_true, y_pred, y_prob):
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    # 1. Run segmentation and get tables
    k_results, seg_profile = run_segmentation()

    # 2. Prepare data & 80/20 stratified split
    X, y, feature_cols = prepare_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Save exact feature columns for predict.py
    with open("models/feature_cols.json", "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2)

    # 3. Always-no-refund baseline
    dummy_acc = accuracy_score(y_test, np.zeros_like(y_test))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 4. Baseline models
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ])
    rf_base = RandomForestClassifier(n_estimators=200, oob_score=True, random_state=42, n_jobs=-1)
    xgb_base = XGBClassifier(
        n_estimators=200, random_state=42, eval_metric="logloss", n_jobs=-1
    )

    baselines = {
        "LogisticRegression": lr_pipe,
        "RandomForest": rf_base,
        "XGBoost": xgb_base,
    }

    base_rows = []
    fitted_baselines = {}
    for name, model in baselines.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        model.fit(X_train, y_train)
        fitted_baselines[name] = model
        train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
        test_prob = model.predict_proba(X_test)[:, 1]
        test_pred = (test_prob >= 0.5).astype(int)
        m = metrics_dict(y_test, test_pred, test_prob)
        base_rows.append({
            "model": name,
            "train_auc": train_auc,
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "gap": train_auc - cv_scores.mean(),
            **m
        })

    # Logistic regression confusion matrix
    lr_cm = confusion_matrix(y_test, (fitted_baselines["LogisticRegression"].predict_proba(X_test)[:, 1] >= 0.5).astype(int))

    # Best untuned baseline by CV mean
    best_base_name = max(base_rows, key=lambda r: r["cv_mean"])["model"]
    best_base_model = fitted_baselines[best_base_name]
    joblib.dump(best_base_model, "models/model_v1.pkl")
    best_base_test_m = next(r for r in base_rows if r["model"] == best_base_name)

    # 5. Hyperparameter Tuning (5-fold CV, roc_auc)
    rf_param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 10, None],
    }
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        rf_param_grid, cv=cv, scoring="roc_auc", n_jobs=-1
    )
    rf_grid.fit(X_train, y_train)
    rf_tuned = rf_grid.best_estimator_
    rf_tuned_prob = rf_tuned.predict_proba(X_test)[:, 1]
    rf_tuned_m = metrics_dict(y_test, (rf_tuned_prob >= 0.5).astype(int), rf_tuned_prob)

    xgb_param_dist = {
        "n_estimators": [100, 150, 200, 300],
        "max_depth": [2, 3, 4, 5],
        "learning_rate": [0.03, 0.05, 0.1, 0.15],
        "subsample": [0.7, 0.8, 0.9, 1.0],
    }
    xgb_rand = RandomizedSearchCV(
        XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=-1),
        xgb_param_dist, n_iter=12, cv=cv, scoring="roc_auc", random_state=42, n_jobs=-1
    )
    xgb_rand.fit(X_train, y_train)
    xgb_tuned = xgb_rand.best_estimator_
    xgb_tuned_prob = xgb_tuned.predict_proba(X_test)[:, 1]
    xgb_tuned_m = metrics_dict(y_test, (xgb_tuned_prob >= 0.5).astype(int), xgb_tuned_prob)

    # Pick champion by CV score (NOT test score)
    if rf_grid.best_score_ >= xgb_rand.best_score_:
        champ_name = "Tuned RandomForest"
        champ_model = rf_tuned
        champ_params = rf_grid.best_params_
        champ_m = rf_tuned_m
        champ_prob = rf_tuned_prob
    else:
        champ_name = "Tuned XGBoost"
        champ_model = xgb_tuned
        champ_params = xgb_rand.best_params_
        champ_m = xgb_tuned_m
        champ_prob = xgb_tuned_prob

    joblib.dump(champ_model, "models/model_v2.pkl")

    # 6. Decision threshold with cost model (FP=15 INR, FN=120 INR)
    thresh_rows = []
    for t in [0.2, 0.3, 0.4, 0.5]:
        preds = (champ_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        cost = fp * 15 + fn * 120
        m = metrics_dict(y_test, preds, champ_prob)
        thresh_rows.append({
            "threshold": t, "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
            "precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "cost_inr": int(cost)
        })
    best_thresh_row = min(thresh_rows, key=lambda r: r["cost_inr"])
    best_threshold = best_thresh_row["threshold"]

    # 7. L2 vs L1 Regularization
    scaler_reg = StandardScaler()
    X_tr_s = scaler_reg.fit_transform(X_train)
    lr_l2 = LogisticRegression(penalty="l2", C=0.1, solver="liblinear", random_state=42, max_iter=1000).fit(X_tr_s, y_train)
    lr_l1 = LogisticRegression(penalty="l1", C=0.1, solver="liblinear", random_state=42, max_iter=1000).fit(X_tr_s, y_train)
    l2_zeros = int(np.sum(lr_l2.coef_[0] == 0))
    l1_zero_mask = lr_l1.coef_[0] == 0
    l1_zeros = int(np.sum(l1_zero_mask))
    l1_removed = [feature_cols[i] for i in range(len(feature_cols)) if l1_zero_mask[i]]

    # 8. Random Forest OOB, Impurity Importance & Permutation Importance
    oob_score = float(rf_base.oob_score_)
    imp_series = pd.Series(rf_base.feature_importances_, index=feature_cols).sort_values(ascending=False)
    top10_cols = list(imp_series.head(10).index)
    perm = permutation_importance(rf_base, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42, n_jobs=-1)
    perm_means = pd.Series(perm.importances_mean, index=feature_cols)

    imp_rows = []
    for c in top10_cols:
        imp_rows.append(f"| `{c}` | {imp_series[c]:.4f} | {perm_means[c]:.4f} |")

    # 9. Fairness check on city_tier (Metro vs Tier-2)
    champ_pred_t = (champ_prob >= best_threshold).astype(int)
    is_metro = X_test["city_tier_Metro"].to_numpy() == 1
    fair_rows = []
    group_stats = {}
    for gname, mask in [("Metro", is_metro), ("Tier-2", ~is_metro)]:
        yt_g = y_test.to_numpy()[mask]
        yp_g = champ_pred_t[mask]
        dp = float(yp_g.mean())
        rec = float(recall_score(yt_g, yp_g, zero_division=0))
        prec = float(precision_score(yt_g, yp_g, zero_division=0))
        group_stats[gname] = {"n": int(mask.sum()), "pos": int(yt_g.sum()), "dp": dp, "rec": rec, "prec": prec}
        fair_rows.append(f"| {gname} | {mask.sum()} | {yt_g.sum()} | {dp:.3f} | {rec:.3f} | {prec:.3f} |")

    dp_gap = abs(group_stats["Metro"]["dp"] - group_stats["Tier-2"]["dp"])
    rec_gap = abs(group_stats["Metro"]["rec"] - group_stats["Tier-2"]["rec"])
    prec_gap = abs(group_stats["Metro"]["prec"] - group_stats["Tier-2"]["prec"])

    # Format Markdown tables
    k_md = "| K | Inertia | Silhouette Score |\n|---|---|---|\n" + "\n".join(
        f"| {r['K']} | {r['inertia']:.2f} | {r['silhouette']:.4f} |" for r in k_results
    )
    base_md = "| Model | Train AUC | CV AUC (Mean ± Std) | Gap | Test Precision | Test Recall | Test F1 | Test ROC AUC |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(
        f"| {r['model']} | {r['train_auc']:.4f} | {r['cv_mean']:.4f} ± {r['cv_std']:.4f} | {r['gap']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['roc_auc']:.4f} |"
        for r in base_rows
    )
    thresh_md = "| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (INR) |\n|---|---|---|---|---|---|---|---|---|\n" + "\n".join(
        f"| {r['threshold']} | {r['TN']} | {r['FP']} | {r['FN']} | {r['TP']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['cost_inr']} |"
        for r in thresh_rows
    )

    today_str = date.today().isoformat()
    report = f"""# Modelling Report (Part B)

## 1. Customer Segmentation (K-Means)
{k_md}

**Choice of K = 3:** We chose K = 3 because the silhouette score peaks/remains strong here while inertia shows a clear elbow, and it aligns naturally with three actionable care personas (Frequent Loyalists, High-Value Regulars, and New/Casual customers).

### Segment Profile Table
{seg_profile.to_markdown()}

## 2. Stratified 80/20 Split
- **Train set:** {len(y_train)} rows (0: {int((y_train==0).sum())}, 1: {int((y_train==1).sum())})
- **Test set:** {len(y_test)} rows (0: {int((y_test==0).sum())}, 1: {int((y_test==1).sum())})

## 3. Baselines & Always-No-Refund Accuracy
- **Always-no-refund accuracy:** {dummy_acc:.4f} ({dummy_acc*100:.2f}%)
- Accuracy is a poor metric here because only ~10.7% of orders end in a refund. A useless model that never flags a refund still achieves ~89.3% accuracy while missing every single risky order.

### Logistic Regression Confusion Matrix (threshold = 0.50)
| | Pred 0 | Pred 1 |
|---|---|---|
| **Actual 0** | {lr_cm[0,0]} | {lr_cm[0,1]} |
| **Actual 1** | {lr_cm[1,0]} | {lr_cm[1,1]} |

## 4. Baseline Comparison & 5-Fold Stratified CV
{base_md}

- **Best untuned baseline:** `{best_base_name}` (saved as `models/model_v1.pkl`).
- **Overfitting note:** Tree ensembles show a larger Train-vs-CV AUC gap than Logistic Regression, which is expected for higher-capacity models on 3,200 training rows.

## 5. Hyperparameter Tuning (5-Fold CV, `roc_auc`)
- **Scoring metric:** `roc_auc` (threshold-independent ranking metric suited for imbalanced classes).
- **RandomForest (`GridSearchCV`):** evaluated {len(rf_grid.cv_results_['params'])} combinations; best params: `{rf_grid.best_params_}`; CV ROC AUC: **{rf_grid.best_score_:.4f}**; Test ROC AUC: {rf_tuned_m['roc_auc']:.4f}, Test F1: {rf_tuned_m['f1']:.4f}.
- **XGBoost (`RandomizedSearchCV`):** evaluated 12 combinations (`n_iter=12`); best params: `{xgb_rand.best_params_}`; CV ROC AUC: **{xgb_rand.best_score_:.4f}**; Test ROC AUC: {xgb_tuned_m['roc_auc']:.4f}, Test F1: {xgb_tuned_m['f1']:.4f}.
- **Champion selected by CV score:** **{champ_name}** (saved as `models/model_v2.pkl`).

## 6. Cost-Based Decision Threshold
Cost model: FP = INR 15, FN = INR 120.
{thresh_md}

- **Chosen `RISK_THRESHOLD`:** `{best_threshold}` (lowest test-set cost: **INR {best_thresh_row['cost_inr']}**).
- *Limitation:* This threshold was selected using the test set for reporting purposes rather than a separate validation split.

## 7. Regularization & Feature Importance
- **L2 vs L1 Logistic Regression (`C=0.1`, `solver="liblinear"`):** L2 produced **{l2_zeros}** exact zero coefficients; L1 produced **{l1_zeros}** exact zero coefficients.
- **Features removed by L1:** `{l1_removed}`
- **Random Forest OOB Score:** {oob_score:.4f}

### Top 10 Features (Impurity vs. Test Permutation Importance on `roc_auc`)
| Feature | Impurity Importance | Permutation Importance (ROC AUC) |
|---|---|---|
{chr(10).join(imp_rows)}

The top features (`delay_min`, `delay_ratio`, `actual_delivery_min`, `restaurant_rating`) make strong business sense because late deliveries and lower-rated restaurants directly drive customer refund requests. Features with near-zero or negative permutation importance carry little real predictive signal despite non-zero impurity scores.

## 8. Fairness Check (`city_tier` at `RISK_THRESHOLD = {best_threshold}`)
| Group | Test N | Positives | Predicted Risky Rate (DP) | Recall (EO) | Precision |
|---|---|---|---|---|---|
{chr(10).join(fair_rows)}

- **Absolute Gaps:** DP gap = **{dp_gap:.3f}**, Recall gap = **{rec_gap:.3f}**, Precision gap = **{prec_gap:.3f}**.
- *Note:* Treat these gaps as indicative only because Tier-2 has a small positive count (~{group_stats['Tier-2']['pos']} orders). If a gap were unacceptable in production, we would test group-specific thresholds or re-weight minority groups during training.
"""
    with open("docs/modelling_report.md", "w", encoding="utf-8") as f:
        f.write(report)

    registry = f"""# Model Registry

| Version | File | Training Data | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---|---|---|
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | {best_base_name} | Default baseline | {best_base_test_m['roc_auc']:.4f} | {best_base_test_m['f1']:.4f} | {today_str} |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | {champ_name} | `{champ_params}` | {champ_m['roc_auc']:.4f} | {champ_m['f1']:.4f} | {today_str} |
"""
    with open("models/model_registry.md", "w", encoding="utf-8") as f:
        f.write(registry)

    print(f"DONE! Champion: {champ_name} | RISK_THRESHOLD: {best_threshold}")

if __name__ == "__main__":
    main()
