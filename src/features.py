import os
import pandas as pd

def build_features(df):
    feat = df.copy()

    # Ensure order_date is datetime
    if not pd.api.types.is_datetime64_any_dtype(feat["order_date"]):
        feat["order_date"] = pd.to_datetime(feat["order_date"], format="%Y-%m-%d", errors="coerce")
        if feat["order_date"].isna().any():
            feat["order_date"] = pd.to_datetime(df["order_date"], format="%d-%m-%Y")

    # 1. Datetime features
    feat["order_month"] = feat["order_date"].dt.month
    feat["order_dayofweek"] = feat["order_date"].dt.dayofweek
    feat["is_weekend"] = feat["order_dayofweek"].isin([5, 6]).astype(int)

    # 2. Derived features
    feat["delay_min"] = feat["actual_delivery_min"] - feat["promised_eta_min"]
    feat["delay_ratio"] = feat["delay_min"] / feat["promised_eta_min"]
    feat["value_per_item"] = feat["order_value_inr"] / feat["items_count"]

    # 3. Binned distance_band (covers full range of delivery_distance_km: 0.4 to 14+)
    bins = [0, 3, 6, 10, 20]
    labels = ["0-3km", "3-6km", "6-10km", "10+km"]
    feat["distance_band"] = pd.cut(feat["delivery_distance_km"], bins=bins, labels=labels, include_lowest=True)

    # 4. Ordinal encoding for membership_level: Basic < Silver < Gold
    membership_map = {"Basic": 0, "Silver": 1, "Gold": 2}
    feat["membership_level_code"] = feat["membership_level"].map(membership_map)

    # 5. One-hot encode nominal columns
    nominal_cols = ["city_tier", "cuisine_category", "payment_mode", "weather"]
    feat = pd.get_dummies(feat, columns=nominal_cols, dtype=int)

    # Drop raw string/date columns not needed for modeling (keep customer_id, order_id, refund_requested)
    drop_cols = ["order_date", "city", "membership_level"]
    feat = feat.drop(columns=[c for c in drop_cols if c in feat.columns])

    return feat

if __name__ == "__main__":
    df_clean = pd.read_csv("data/processed/orders_clean.csv")
    df_feat = build_features(df_clean)
    os.makedirs("data/processed", exist_ok=True)
    df_feat.to_csv("data/processed/orders_features.csv", index=False)
    print("Features shape:", df_feat.shape)
    print("Missing distance_band:", int(df_feat["distance_band"].isna().sum()))
    print("Missing total:", int(df_feat.isna().sum().sum()))
