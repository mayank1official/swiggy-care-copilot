import os
import pandas as pd
import numpy as np

def read_orders(path="data/raw/orders.csv"):
    return pd.read_csv(path)

def read_tickets(path="data/raw/tickets.csv"):
    return pd.read_csv(path)

def audit_orders(df):
    return {
        "shape": df.shape,
        "dtypes": df.dtypes,
        "missing": df.isna().sum(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.describe()
    }

def clean_orders(df):
    # 1. Remove exact duplicate rows keeping first occurrence
    cleaned = df.drop_duplicates(keep="first").copy()

    # 2. Convert order_date to real datetime using explicit format
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%d-%m-%Y")

    # 3. Fill missing values with median (robust against outliers)
    rating_med = cleaned["restaurant_rating"].median()
    age_med = cleaned["customer_age"].median()
    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(rating_med)
    cleaned["customer_age"] = cleaned["customer_age"].fillna(age_med)

    # 4. Flag order_value_inr outliers using the 1.5 * IQR rule (do NOT delete them)
    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower_fence) |
        (cleaned["order_value_inr"] > upper_fence)
    )

    return cleaned

if __name__ == "__main__":
    raw = read_orders()
    cleaned = clean_orders(raw)
    os.makedirs("data/processed", exist_ok=True)
    cleaned.to_csv("data/processed/orders_clean.csv", index=False)
    print("Cleaned shape:", cleaned.shape)
    print("Missing values:", int(cleaned.isna().sum().sum()))
    print("Unique order_ids:", cleaned["order_id"].nunique())
    print("Flagged high-value orders:", int(cleaned["is_high_value_order"].sum()))
