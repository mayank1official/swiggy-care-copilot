import json
import joblib
import pandas as pd
from src.features import build_features

RISK_THRESHOLD = 0.2

def load_model(version="v2"):
    if version == "v1":
        return joblib.load("models/model_v1.pkl")
    elif version == "v2":
        return joblib.load("models/model_v2.pkl")
    raise ValueError(f"Unknown model version: {version}")

def _prepare_frame(df_clean):
    df_feat = build_features(df_clean)
    seg_map = pd.read_csv("data/processed/customer_segments.csv")
    df_feat = df_feat.merge(seg_map, on="customer_id", how="left")
    df_feat["segment"] = df_feat["segment"].fillna("New / Casual")
    df_feat = pd.get_dummies(df_feat, columns=["segment"], dtype=int)
    if "distance_band" in df_feat.columns:
        df_feat = pd.get_dummies(df_feat, columns=["distance_band"], dtype=int)
    if "is_high_value_order" in df_feat.columns:
        df_feat["is_high_value_order"] = df_feat["is_high_value_order"].astype(int)

    with open("models/feature_cols.json", "r", encoding="utf-8") as f:
        feature_cols = json.load(f)

    for c in feature_cols:
        if c not in df_feat.columns:
            df_feat[c] = 0
    return df_feat[feature_cols]

def predict_one(order_dict, version="v2"):
    model = load_model(version)
    df = pd.DataFrame([order_dict])
    X = _prepare_frame(df)
    return float(model.predict_proba(X)[0, 1])

def predict_batch(input_csv, output_csv, version="v2"):
    model = load_model(version)
    df = pd.read_csv(input_csv)
    X = _prepare_frame(df)
    probs = model.predict_proba(X)[:, 1]
    out = df.copy()
    out["risk_probability"] = probs
    out["high_risk_flag"] = (probs >= RISK_THRESHOLD).astype(int)
    out.to_csv(output_csv, index=False)
    return probs
