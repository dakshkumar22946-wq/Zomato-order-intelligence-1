# Part B Stage 1 — Delivery-time (ETA) regression model

## Problem framing

- **Target**: `delivery_time_min`
- **Problem type**: Regression
- **Primary metric**: RMSE (minutes)
- **Baseline**: predict training mean → test RMSE = **14.7496**
- **Success criterion**: final model must reduce test RMSE by ≥ 30% → target ≤ **10.3247**
- **Final model test RMSE**: **5.3561** → **meets** the target.

## Leakage register

| Column | Reason for exclusion / decision |
|--------|---------------------------------|
| order_id | identifier, not predictive |
| cancelled | target of Stage 2, future outcome |
| refund_issued | recorded after order outcome, pure leakage |
| delivery_time_min | target of Stage 1 |
| prep_time_min | Kept — available / estimated at order time |
| rider_load | Kept — available at order time |

## Validation protocol

- Single 80/20 ETA validation split of the training set (seed 42) used for all `val_rmse` and early stopping.
- Test set used only once, after model selection.
- All preprocessing statistics learned on training data only.
- Linear design matrix rank check: 32 (full rank relative to columns+intercept).

## Key results

- Best KNN k = 13
- Best Ridge / Lasso / ElasticNet alphas and CV-RMSE reported above.
- Lasso set 22 coefficients exactly to zero.
- Random Forest OOB R² = 0.8688, validation R² = 0.8635
- Final test metrics: RMSE=5.3561, MAE=3.9207, R²=0.8681

## Residual & segment analysis (test set)

- Residual mean = -0.009, std = 5.356
- A typical estimate is off by roughly the MAE minutes.
- Error tends to grow with distance; the model is least reliable on long-distance and heavy-rain orders.

## Artefact

- Saved as `models/eta_pipeline.joblib` (3.74 MB)
- SHA-256: `d6a9f0dbd3da1bcfee1133e428e9b01bb69eacfd76d4ba792dfc1723b2596221`
- Never load a model file from an untrusted source.
