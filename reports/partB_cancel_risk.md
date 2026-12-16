# Part B Stage 2 — Cancellation-risk classifier

## Framing and imbalance

- Positive class = cancelled order
- Train positives: 626 / 9568 (0.0654)
- Test positives: 157 / 2392 (0.0656)
- Dummy (never cancel) accuracy: 0.9344
- No-skill PR-AUC: 0.0656
- Accuracy and ROC-AUC are poor headline metrics because the positive class is rare (~6.5%). PR-AUC focuses on the positive class and is preferred.

## Leakage audit

- Logistic regression using `refund_issued` + `delivery_time_min` achieved ROC-AUC ≈ 0.9975 on test (reporting figure only).
- These columns are unavailable at order time and were removed. Leakage register updated.

## Five-approach comparison (stratified 5-fold CV)

| approach    |   precision |   recall |     f1 |   pr_auc |   roc_auc |   pr_auc_std |
|:------------|------------:|---------:|-------:|---------:|----------:|-------------:|
| LR_default  |      0.4706 |   0.0511 | 0.0922 |   0.2521 |    0.7784 |         0.03 |
| LR_balanced |      0.1524 |   0.6821 | 0.2492 |   0.2412 |    0.7762 |         0.03 |
| LR_SMOTE    |      0.155  |   0.6917 | 0.2533 |   0.2431 |    0.7752 |         0.03 |
| RF_balanced |      0.2722 |   0.2987 | 0.2848 |   0.2288 |    0.7675 |         0.03 |
| XGB_spw     |      0.2134 |   0.2588 | 0.2339 |   0.1802 |    0.7073 |         0.03 |

Best by mean CV PR-AUC: **LR_default**

## Threshold tuning by business cost

- Cost of FN = INR 120, cost of FP = INR 15
- Sweep 0.05 → 0.95 step 0.01 on training out-of-fold probabilities
- Selected threshold: **0.39**
- Expected cost on train OOF: 5590.5 INR per 1,000 orders
- Test cost at chosen threshold: 5944.8 INR / 1,000
- Test cost at 0.5: 5926.0 INR / 1,000

## Artefacts

- `models/cancel_pipeline.joblib` (1.17 MB)
- `models/cancel_threshold.json` (threshold = 0.39)

## Decision tree (pruned, depth ≤ 4) for illustration

```
|--- feature_0 <= 1.52
|   |--- feature_26 <= 0.50
|   |   |--- feature_4 <= 0.02
|   |   |   |--- feature_2 <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- feature_2 >  0.36
|   |   |   |   |--- class: 0
|   |   |--- feature_4 >  0.02
|   |   |   |--- feature_2 <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- feature_2 >  1.07
|   |   |   |   |--- class: 0
|   |--- feature_26 >  0.50
|   |   |--- feature_2 <= 1.78
|   |   |   |--- feature_4 <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- feature_4 >  0.05
|   |   |   |   |--- class: 0
|   |   |--- feature_2 >  1.78
|   |   |   |--- feature_4 <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- feature_4 >  -0.07
|   |   |   |   |--- class: 1
|--- feature_0 >  1.52
|   |--- feature_2 <= 0.36
|   |   |--- feature_26 <= 0.50
|   |   |   |--- feature_4 <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- feature_4 >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- feature_26 >  0.50
|   |   |   |--- feature_4 <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- feature_4 >  -0.16
|   |   |   |   |--- class: 0
|   |--- feature_2 >  0.36
|   |   |--- feature_23 <= 0.50
|   |   |   |--- feature_4 <= -0.27
|   |   |   |   |--- class: 0
|   |   |   |--- feature_4 >  -0.27
|   |   |   |   |--- class: 0
|   |   |--- feature_23 >  0.50
|   |   |   |--- class: 1

```
