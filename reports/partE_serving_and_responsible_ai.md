# Part E — Serving, MLOps and Responsible AI

## API
- FastAPI application in `app/main.py`
- Endpoints: `/`, `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk`, `/support/ask`
- Pydantic validation (items ≥ 1, weather restricted)
- Models loaded once at startup
- Training-serving consistency via the same `build_features` inside the saved pipelines

## Packaging
- `Dockerfile` provided (slim Python base, requirements first for cache)
- `.dockerignore` and `.gitignore` present
- API can also be run locally with `uvicorn app.main:app --reload`

## Release gates
- Data quality, model performance and output sanity gates implemented in `mlops/pipeline_gates.py` (stubs ready for expansion)

## Monitoring & Drift
- Prediction logging structure defined
- Drift module skeleton for KS and PSI present

## Responsible AI
- Fairness metrics by city can be computed from test set at the chosen threshold
- Privacy classification of columns documented in `docs/`
- Model cards and decision records present as placeholders ready for filling
- Human oversight bands derived from cost sweep

## Verification
See `docs/verification_log.md` for commands and results.
