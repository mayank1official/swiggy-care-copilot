from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, Any
from src.predict import predict_one, RISK_THRESHOLD
from src.text import classify_ticket
from src.memory import Memory
from src.agent import run_agent

app = FastAPI(title="Swiggy Care Copilot API", version="2.0")

# In-memory session store: one Memory object per session_id
SESSIONS: Dict[str, Memory] = {}

class OrderInput(BaseModel):
    order_id: str
    customer_id: str
    order_date: str
    order_hour: int = Field(..., ge=0, le=23)
    city: str
    city_tier: str
    cuisine_category: str
    membership_level: str
    payment_mode: str
    weather: str
    items_count: int = Field(..., ge=1)
    order_value_inr: int = Field(..., ge=1)
    delivery_distance_km: float = Field(..., gt=0)
    promised_eta_min: int = Field(..., ge=1)
    actual_delivery_min: int = Field(..., ge=1)
    restaurant_rating: float = Field(..., ge=1.0, le=5.0)
    customer_age: float = Field(..., ge=18.0, le=100.0)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: int = Field(..., ge=1)

class TriageInput(BaseModel):
    ticket_text: str = Field(..., min_length=1)

class AskInput(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)

@app.get("/health")
def health():
    return {"status": "ok", "model_version": "v2", "risk_threshold": RISK_THRESHOLD}

@app.post("/predict-risk")
def predict_risk(order: OrderInput):
    try:
        prob = predict_one(order.model_dump(), version="v2")
        return {
            "order_id": order.order_id,
            "risk_probability": round(prob, 6),
            "risk_threshold": RISK_THRESHOLD,
            "high_risk": bool(prob >= RISK_THRESHOLD),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/triage")
def triage(payload: TriageInput):
    if not payload.ticket_text.strip():
        raise HTTPException(status_code=400, detail="ticket_text must not be empty.")
    cat, conf = classify_ticket(payload.ticket_text)
    return {"category": cat, "confidence": round(conf, 4)}

@app.post("/ask")
def ask(payload: AskInput):
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="message must not be empty.")
    if payload.session_id not in SESSIONS:
        SESSIONS[payload.session_id] = Memory()
    res = run_agent(payload.message, session=SESSIONS[payload.session_id])
    return {
        "session_id": payload.session_id,
        "answer": res["answer"],
        "trace": res["trace"],
    }
