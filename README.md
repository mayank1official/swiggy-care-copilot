# Swiggy Care Copilot

## Overview
End-to-end ML and care-operations system built across six connected parts:
- **Part A:** Data audit, cleaning, and feature engineering (`src/data.py`, `src/features.py`).
- **Part B:** Customer segmentation and refund-risk modeling (`src/segments.py`, `src/train.py`, `src/predict.py`).
- **Part C:** Ticket text classification (`src/text.py`).
- **Part D:** Policy retrieval (RAG) with local deterministic `mock_llm` (`src/rag.py`, `src/llm.py`).
- **Part E:** Care agent with tools and memory (`src/tools.py`, `src/memory.py`, `src/agent.py`).
- **Part F:** FastAPI serving (`app.py`), request log, benchmarks, and model card.

## Setup
```bash
python -m venv venv
pip install -r requirements.txt
```

## How to Reproduce
```bash
python src/generate_data.py
python src/data.py
python src/features.py
python -m src.train
python -m src.text
python -m src.rag
uvicorn app:app --reload
```

## Repository Layout
Folders: `data/raw/`, `data/processed/`, `notebooks/`, `src/`, `models/`, `prompts/`, `docs/`.
Root files: `README.md`, `requirements.txt`, `app.py`.

## Versions Used
- Python: 3.13.18
- NumPy: 2.4.6
- pandas: 2.2.3
- scikit-learn: 1.6.1
- XGBoost: 3.4.1
- PyTorch: 2.14.1+cpu
- FastAPI: 0.168.1

## Results Summary
| Part | Model / Method | Key Metric |
|---|---|---|
| Part B | Tuned XGBoost (`model_v2.pkl`) | Test ROC AUC = 0.7903, Test F1 = 0.3462, `RISK_THRESHOLD = 0.2` |
| Part C | TF-IDF + LogReg (`ticket_tfidf_v1.pkl`) | Test Macro-F1 = **0.9500** |
| Part C | MiniLM + PyTorch MLP (`ticket_mlp_v1.pt`) | Test Macro-F1 = **0.9779** |
| Part D | Section Chunker (Semantic) | Hit@1 = **10/12**, Hit@3 = **11/12** |
| Part D | Keyword Baseline | Hit@1 = **5/12** |
| Part D | `mock_llm` (`MIN_SCORE = 0.28`) | Out-of-scope refused = **3/3** |

## Model Card
- **Intended Use:** Flag high-refund-risk orders, route tickets, and answer policy questions with citations.
- **Data:** Entirely synthetic data from `src/generate_data.py` (`SEED = 2604`). No real customer data.
- **Fairness:** Evaluated `Metro` vs `Tier-2` in `docs/modelling_report.md` (small Tier-2 sample; indicative only).
- **Limitations:** Synthetic data; `RISK_THRESHOLD` chosen on the test set; global medians/segments.
- **Human Oversight:** High-risk orders require human review before any automatic rejection (Policy P12).

## Monitoring and Retraining
1. **Refund Rate Drift:** Retrain if weekly refund rate shifts by >±2.0% from 10.675% for 2 weeks.
2. **Delay Distribution:** Retrain if mean `delay_min` shifts by >±5 minutes.
3. **Ticket Category Mix:** Retrain if any category share shifts by >±10% or confidence drops <0.65.

## Versioning
- **Git:** `src/`, `app.py`, `requirements.txt`, `prompts/`, `docs/`, `README.md`, `models/model_registry.md`.
- **DVC (production):** Large datasets (`data/`) and binary weights (`.pkl`, `.pt`, `.npy`).
- A model trained on one data version cannot be reproduced from code alone because training the same code on a different data snapshot produces different learned weights and metrics.

## Responsible AI Checklist
1. Data representativeness — Met (synthetic scope noted in Model Card).
2. Missing data and outliers handled — Met (`src/data.py`, `docs/data_audit.md`).
3. Bias evaluated on all groups — Met (`docs/modelling_report.md`).
4. Stability under cross-validation — Met (5-fold stratified CV).
5. Explainability — Met (L1/L2, impurity & permutation importance).
6. Privacy — Met (synthetic only, no secrets).
7. Human oversight for high-risk decisions — Met (Policy P12).
8. Continuous monitoring — Met (Monitoring and Retraining section above).
