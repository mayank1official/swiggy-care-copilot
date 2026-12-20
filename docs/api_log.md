# API Request Log & Batch vs. Real-Time Benchmark (Part F)

## Server Startup Command
```bash
uvicorn app:app --reload
```
*(Tested locally in-process via FastAPI `TestClient`.)*

## Endpoint Request/Response Log
### POST `/predict-risk` — Valid 1 (232.44 ms, HTTP 200)
**Request:**
```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```
**Response:**
```json
{
  "order_id": "ORD001627",
  "risk_probability": 0.248357,
  "risk_threshold": 0.2,
  "high_risk": true
}
```

### POST `/predict-risk` — Valid 2 (92.18 ms, HTTP 200)
**Request:**
```json
{
  "order_id": "ORD001259",
  "customer_id": "C0788",
  "order_date": "2026-06-17",
  "order_hour": 14,
  "city": "Jaipur",
  "city_tier": "Tier-2",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 276,
  "delivery_distance_km": 6.5,
  "promised_eta_min": 44,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.1,
  "customer_age": 21.0,
  "customer_tenure_days": 633,
  "orders_last_90d": 21,
  "avg_order_value_inr": 337,
  "is_high_value_order": false
}
```
**Response:**
```json
{
  "order_id": "ORD001259",
  "risk_probability": 0.032598,
  "risk_threshold": 0.2,
  "high_risk": false
}
```

### POST `/predict-risk` — Invalid (missing fields) (10.72 ms, HTTP 422)
**Request:**
```json
{
  "order_id": "ORD000001"
}
```
**Response:**
```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_id"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_date"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_hour"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "city"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "city_tier"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "cuisine_category"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "membership_level"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "payment_mode"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "weather"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_value_inr"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "delivery_distance_km"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "promised_eta_min"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "actual_delivery_min"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "restaurant_rating"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_age"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_tenure_days"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "orders_last_90d"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "avg_order_value_inr"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000001"
      }
    }
  ]
}
```

### POST `/triage` — Valid 1 (16.64 ms, HTTP 200)
**Request:**
```json
{
  "ticket_text": "My order is very late and the rider is stuck"
}
```
**Response:**
```json
{
  "category": "late_delivery",
  "confidence": 0.6437
}
```

### POST `/triage` — Valid 2 (7.60 ms, HTTP 200)
**Request:**
```json
{
  "ticket_text": "Money got debited from UPI but order failed"
}
```
**Response:**
```json
{
  "category": "payment_failure",
  "confidence": 0.7929
}
```

### POST `/triage` — Invalid (empty text) (6.37 ms, HTTP 422)
**Request:**
```json
{
  "ticket_text": ""
}
```
**Response:**
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "ticket_text"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

### POST `/ask` — Valid 1 (125.66 ms, HTTP 200)
**Request:**
```json
{
  "message": "ORD000266 was delivered so late, what do I get?",
  "session_id": "demo1"
}
```
**Response:**
```json
{
  "session_id": "demo1",
  "answer": "Order ORD000266 (promised 30 min, actual 134 min) had a delay of 104 minutes. Under policy P01, compensation is INR 100. Predicted refund risk is 0.792 (high risk: True). [P01]",
  "trace": [
    {
      "thought": "Valid order ID ORD000266 detected (category=wrong_or_missing_item). Look up order details first.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Check late-delivery compensation for ORD000266 under policy P01.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Estimate refund risk for ORD000266 using model_v2.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.7924,
        "risk_threshold": 0.2,
        "high_risk": true
      }
    }
  ]
}
```

### POST `/ask` — Valid 2 (85.98 ms, HTTP 200)
**Request:**
```json
{
  "message": "How long does a card refund take?",
  "session_id": "demo1"
}
```
**Response:**
```json
{
  "session_id": "demo1",
  "answer": ". Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "trace": [
    {
      "thought": "Policy/general care question detected (category=refund_status). Search policy handbook.",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a card refund take?"
      },
      "observation": [
        {
          "id": "P02",
          "score": 0.7222
        },
        {
          "id": "P01",
          "score": 0.379
        },
        {
          "id": "P05",
          "score": 0.3724
        }
      ]
    }
  ]
}
```

### POST `/ask` — Invalid (missing session_id) (7.05 ms, HTTP 422)
**Request:**
```json
{
  "message": "Hello"
}
```
**Response:**
```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "session_id"
      ],
      "msg": "Field required",
      "input": {
        "message": "Hello"
      }
    }
  ]
}
```

## Batch vs. Real-Time Prediction Benchmark
| Mode | Orders Scored | Total Time (ms) | Time per Order (ms) |
|---|---|---|---|
| Real-time (`predict_one`, 100 calls) | 100 | 7633.97 | 76.34 |
| Batch (`predict_batch`, full CSV) | 4000 | 190.95 | 0.0477 |

- **Agreement check (first 20 orders, in-memory):** max absolute difference = `0.00e+00` (within `1e-9`).

### When to Use Each Mode
Use **batch prediction (`predict_batch`)** for scheduled offline operations such as a nightly list of orders to proactively flag for care review, because scoring all 4,000 rows in one vectorized pass is dramatically faster per order. Use **real-time prediction (`predict_one` via `/predict-risk`)** during live customer chats or incoming order escalations, where care agents need an immediate single-order risk score before replying or approving a refund.