import os
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]

def run_segmentation(
    features_path="data/processed/orders_features.csv",
    orders_model_path="data/processed/orders_model.csv",
    cust_seg_path="data/processed/customer_segments.csv",
    model_path="models/segmenter.pkl",
    chosen_k=3,
):
    df = pd.read_csv(features_path)
    cust = df.groupby("customer_id", as_index=False)[SEG_COLS].first()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cust[SEG_COLS])

    k_results = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        k_results.append({"K": k, "inertia": float(km.inertia_), "silhouette": float(sil)})

    # Fit final model with chosen_k
    final_km = KMeans(n_clusters=chosen_k, random_state=42, n_init=10)
    cust["cluster"] = final_km.fit_predict(X_scaled)

    # Assign meaningful business names based on cluster profiles
    summary = cust.groupby("cluster")[SEG_COLS].mean()
    names = {}
    freq_id = summary["orders_last_90d"].idxmax()
    names[freq_id] = "Frequent Loyalists"
    remaining = [c for c in summary.index if c != freq_id]
    high_val_id = summary.loc[remaining, "avg_order_value_inr"].idxmax()
    names[high_val_id] = "High-Value Regulars"
    for c in remaining:
        if c != high_val_id:
            names[c] = "New / Casual"

    cust["segment"] = cust["cluster"].map(names)
    cust_map = cust[["customer_id", "segment"]].copy()

    df_model = df.merge(cust_map, on="customer_id", how="left")

    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    df_model.to_csv(orders_model_path, index=False)
    cust_map.to_csv(cust_seg_path, index=False)
    joblib.dump({"scaler": scaler, "kmeans": final_km, "cluster_names": names, "cols": SEG_COLS}, model_path)

    # Build profile table
    order_refund = df_model.groupby("segment")["refund_requested"].mean().mul(100).round(2)
    profile = cust.groupby("segment").agg(
        customers=("customer_id", "count"),
        mean_orders_90d=("orders_last_90d", "mean"),
        mean_aov_inr=("avg_order_value_inr", "mean"),
        mean_tenure_days=("customer_tenure_days", "mean"),
    ).round(2)
    profile["order_refund_rate_pct"] = order_refund

    return k_results, profile

if __name__ == "__main__":
    k_results, profile = run_segmentation()
    print("K-Means evaluation:")
    for r in k_results:
        print(r)
    print("\nSegment Profile:")
    print(profile)
