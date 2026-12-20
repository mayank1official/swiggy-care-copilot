import re
import pandas as pd
from src.predict import predict_one, RISK_THRESHOLD
from src.rag import retrieve

ORDER_ID_RE = re.compile(r"^ORD\d{6}$")
_ORDERS_DF = None

def _load_orders():
    global _ORDERS_DF
    if _ORDERS_DF is None:
        _ORDERS_DF = pd.read_csv("data/processed/orders_clean.csv")
    return _ORDERS_DF

def get_order_details(order_id):
    """Look up an order in orders_clean.csv by ORD###### and return key details or an error dict."""
    if not isinstance(order_id, str) or not ORDER_ID_RE.match(order_id.strip()):
        return {"error": f"Malformed order ID: '{order_id}'. Expected format ORD followed by 6 digits."}
    oid = order_id.strip()
    df = _load_orders()
    match = df[df["order_id"] == oid]
    if match.empty:
        return {"error": f"Order {oid} was not found."}
    row = match.iloc[0]
    delay_min = int(row["actual_delivery_min"] - row["promised_eta_min"])
    return {
        "order_id": str(row["order_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": int(row["promised_eta_min"]),
        "actual_delivery_min": int(row["actual_delivery_min"]),
        "delay_min": delay_min,
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }

def check_delay_compensation(order_id):
    """Apply policy P01 to determine late-delivery wallet credit (INR 0, 50, or 100)."""
    details = get_order_details(order_id)
    if "error" in details:
        return details
    delay = details["delay_min"]
    if delay >= 60:
        comp = 100
    elif delay >= 30:
        comp = 50
    else:
        comp = 0
    return {
        "order_id": details["order_id"],
        "delay_min": delay,
        "compensation_inr": comp,
        "policy_id": "P01",
    }

def predict_refund_risk(order_id):
    """Build features for the order, run models/model_v2.pkl, and compare against RISK_THRESHOLD."""
    if not isinstance(order_id, str) or not ORDER_ID_RE.match(order_id.strip()):
        return {"error": f"Malformed order ID: '{order_id}'."}
    oid = order_id.strip()
    df = _load_orders()
    match = df[df["order_id"] == oid]
    if match.empty:
        return {"error": f"Order {oid} was not found."}
    row_dict = match.iloc[0].drop(labels=["refund_requested"]).to_dict()
    prob = predict_one(row_dict, version="v2")
    return {
        "order_id": oid,
        "risk_probability": round(prob, 4),
        "risk_threshold": RISK_THRESHOLD,
        "high_risk": bool(prob >= RISK_THRESHOLD),
    }

def search_policy(query):
    """Retrieve the top-3 matching care policy sections from Part D's vector store."""
    return {"query": query, "results": retrieve(query, k=3)}
