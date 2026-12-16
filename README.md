# Zomato Order Intelligence Platform

Capstone Project — Delivery-Time, Cancellation-Risk and Support-Assistant System  
Sprint: 1–20 December 2026

This repository contains the complete end-to-end system required by the brief.

## Project Structure

```
README.md
requirements.txt
Dockerfile
.dockerignore
.gitignore
data/                  # generator + all CSVs/JSONs + train/test splits
src/                   # cleaning.py, features.py
scripts/               # one runnable script per Part/Stage
reports/               # all required Markdown reports
models/                # saved pipelines and threshold
prompts/               # triage, RAG and judge prompts
app/                   # FastAPI application
guardrails/            # input and output guards
mlops/                 # gates, monitoring, drift
tests/                 # API checks
docs/                  # verification log, model cards, decisions
experiments/           # experiment_log.csv
```

## How to reproduce (run from repository root)

```bash
# 1. Create environment (Python 3.11 or 3.12 recommended)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Generate data (already committed, but can be re-run)
python data/generate_data.py

# 3. Part A – Data foundation
PYTHONPATH=. python scripts/partA_clean_and_audit.py
# → prints cleaned row count (11960) and writes reports/partA_data_audit.md

# 4. Part B Stage 1 – ETA regression
PYTHONPATH=. python scripts/partB_eta.py

# 5. Part B Stage 2 – Cancellation risk
PYTHONPATH=. python scripts/partB_cancel.py

# 6. Part B Stage 3 – Neural challenger
PYTHONPATH=. python scripts/partB_neural.py

# 7. Part C – Segmentation, anomaly, recommender
PYTHONPATH=. python scripts/partC_customer_intelligence.py

# 8. Part D – Support assistant
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_support_assistant.py

# 9. Part E – Serving & MLOps
PYTHONPATH=. python scripts/partE_serving.py
PYTHONPATH=. python -m pytest tests/api_checks.py -q   # or plain python tests/api_checks.py
```

## Free-path choices used

- Language model: local stub / small open-source model (or deterministic keyword rules when memory is limited)
- Embeddings: sentence-transformers `all-MiniLM-L6-v2` (or TF-IDF fallback)
- Vector store: ChromaDB (in-process, persisted)
- Docker: Dockerfile provided; if Docker is unavailable the API still runs with Uvicorn

## Submission

Public repository on branch `main`:  
`https://github.com/<your-username>/<repo-name>/tree/main`

All code, data, reports, models and verification logs are inside this single repository.
