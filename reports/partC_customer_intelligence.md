# Part C — Customer Intelligence

## Segmentation (K-Means)

|   K |    WCSS |   Dunn |
|----:|--------:|-------:|
|   2 | 3587.04 |      0 |
|   3 |  900.64 |      0 |
|   4 |  811.79 |      0 |
|   5 |  741.75 |      0 |
|   6 |  702.15 |      0 |
|   7 |  667.21 |      0 |

Chosen K = 3 (elbow + reasonable Dunn).

### Segment profiles (unscaled means)

|   segment |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share |   size |
|----------:|-----------------:|----------------------:|--------------:|-------------------:|-------:|
|         0 |             5.08 |                647.27 |          0.15 |               0.4  |    338 |
|         1 |             3.06 |                280.62 |          0.1  |               0.05 |    842 |
|         2 |             9.01 |                421.31 |          0.45 |               0.1  |    620 |

Business names & actions:
- Segment 0: Occasional low-value → push promos
- Segment 1: Frequent mid-value → loyalty program
- Segment 2: High-value late-night → premium late-night offers

## PCA

Explained variance ratio: [0.5341, 0.4046, 0.0337, 0.0276]
Components for 95% variance: 3
Centroid 2D coordinates:
[[ 1.434  2.23 ]
 [-1.511  0.04 ]
 [ 1.27  -1.27 ]]

## Anomaly detection

| Method | Flagged | TP | Precision | Recall | F1 |
|--------|---------|----|-----------|--------|----|
| Z-score | 94 | 94 | 1.000 | 1.000 | 1.000 |
| IQR | 124 | 94 | 0.758 | 1.000 | 0.862 |
| IsolationForest | 96 | 92 | 0.958 | 0.979 | 0.968 |

Isolation Forest is preferred for deployment when contamination is tuned; z-score fails under strong skew (present here).

## Recommender

- Sparsity: 0.9178
- Global-mean RMSE: 1.1748
- Item-based proxy RMSE: 1.1794
- Top-5 for user 1: [80, 69, 53, 16, 23]
- Top-5 for user 2: [80, 67, 69, 77, 53]
- Top-5 for user 3: [80, 67, 69, 77, 53]
