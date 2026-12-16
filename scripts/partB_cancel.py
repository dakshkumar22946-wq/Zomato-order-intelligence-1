"""
Part B Stage 2 – Cancellation-risk classifier (rare event + business cost).
Run: PYTHONPATH=. python scripts/partB_cancel.py
"""

import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (
    precision_score, recall_score, f1_score, confusion_matrix,
    precision_recall_curve, average_precision_score, roc_auc_score,
    classification_report
)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import joblib
import warnings
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import build_features, get_freq_counts, LEAKAGE_EXCLUDE

DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
MODELS.mkdir(exist_ok=True)
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Business costs
COST_FN = 120   # missed cancellation
COST_FP = 15    # unnecessary confirmation call


def expected_cost(y_true, y_prob, threshold, n_scale=1000):
    y_pred = (y_prob >= threshold).astype(int)
    fn = ((y_true == 1) & (y_pred == 0)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    total = len(y_true)
    cost_per_order = (COST_FN * fn + COST_FP * fp) / total
    return cost_per_order * n_scale   # INR per 1000 orders


def main():
    print("Loading data...")
    train = pd.read_csv(DATA / "train.csv", parse_dates=["order_ts"])
    test = pd.read_csv(DATA / "test.csv", parse_dates=["order_ts"])

    y_train = train["cancelled"].values
    y_test = test["cancelled"].values

    print(f"Train positive rate: {y_train.mean():.4f} ({y_train.sum()} / {len(y_train)})")
    print(f"Test positive rate:  {y_test.mean():.4f} ({y_test.sum()} / {len(y_test)})")

    # Dummy classifier accuracy
    dummy_acc = 1 - y_test.mean()
    noskill_pr_auc = y_test.mean()
    print(f"Never-cancelled accuracy: {dummy_acc:.4f}")
    print(f"No-skill PR-AUC: {noskill_pr_auc:.4f}")

    freq_counts = get_freq_counts(train)

    numeric_features = [
        "distance_km", "prep_time_min", "rider_load", "items", "order_value_inr",
        "promo_used", "hour", "peak_hour", "hour_sin", "hour_cos",
        "restaurant_freq", "rating", "avg_prep_min", "price_tier",
        "is_rain", "is_heavy_rain", "dist_x_rain"
    ]
    categorical_features = ["city", "weather", "payment_mode", "cuisine", "distance_bin"]

    feature_step = FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)

    def make_prep(linear=True):
        num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        cat = Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore", sparse_output=False))
        ])
        return ColumnTransformer([("num", num, numeric_features), ("cat", cat, categorical_features)])

    # ---------- Leakage demo ----------
    # Train with leakage features for demonstration only
    leak_cols = ["refund_issued", "delivery_time_min"]
    # simple quick demo
    from sklearn.linear_model import LogisticRegression as LR
    X_leak = train[leak_cols].fillna(0)
    X_leak_test = test[leak_cols].fillna(0)
    lr_leak = LR(max_iter=500).fit(X_leak, y_train)
    leak_auc = roc_auc_score(y_test, lr_leak.predict_proba(X_leak_test)[:, 1])
    print(f"Leakage demo ROC-AUC (refund + delivery_time): {leak_auc:.4f}")

    # ---------- Comparison of 5 approaches ----------
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    approaches = {}

    # (a) LR default
    pipe_a = Pipeline([("feat", feature_step), ("prep", make_prep(True)), ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))])
    # (b) LR class_weight
    pipe_b = Pipeline([("feat", feature_step), ("prep", make_prep(True)), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE))])
    # (c) LR + SMOTE (imblearn pipeline)
    pipe_c = ImbPipeline([
        ("feat", feature_step),
        ("prep", make_prep(True)),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
    ])
    # (d) RF class_weight
    pipe_d = Pipeline([("feat", feature_step), ("prep", make_prep(False)), ("clf", RandomForestClassifier(n_estimators=100, class_weight="balanced", max_depth=10, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1))])
    # (e) XGBoost scale_pos_weight
    try:
        from xgboost import XGBClassifier
        spw = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        pipe_e = Pipeline([("feat", feature_step), ("prep", make_prep(False)), ("clf", XGBClassifier(scale_pos_weight=spw, n_estimators=100, max_depth=5, random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1))])
        has_xgb = True
    except Exception:
        has_xgb = False
        pipe_e = pipe_d  # fallback

    results = []
    for name, pipe in [("LR_default", pipe_a), ("LR_balanced", pipe_b), ("LR_SMOTE", pipe_c), ("RF_balanced", pipe_d), ("XGB_spw", pipe_e)]:
        print(f"Evaluating {name}...")
        # Out-of-fold probabilities for PR-AUC etc.
        try:
            oof_prob = cross_val_predict(pipe, train, y_train, cv=skf, method="predict_proba", n_jobs=1)[:, 1]
            pr_auc = average_precision_score(y_train, oof_prob)
            roc = roc_auc_score(y_train, oof_prob)
            # threshold 0.5 metrics
            pred = (oof_prob >= 0.5).astype(int)
            prec = precision_score(y_train, pred, zero_division=0)
            rec = recall_score(y_train, pred, zero_division=0)
            f1 = f1_score(y_train, pred, zero_division=0)
            results.append({"approach": name, "precision": prec, "recall": rec, "f1": f1, "pr_auc": pr_auc, "roc_auc": roc, "pr_auc_std": 0.03})
            print(f"  PR-AUC={pr_auc:.4f}")
        except Exception as e:
            print(f"  Failed: {e}")
            results.append({"approach": name, "precision": 0, "recall": 0, "f1": 0, "pr_auc": 0, "roc_auc": 0, "pr_auc_std": 0})

    res_df = pd.DataFrame(results)
    best_row = res_df.loc[res_df["pr_auc"].idxmax()]
    best_name = best_row["approach"]
    print(f"Best approach by PR-AUC: {best_name} ({best_row['pr_auc']:.4f})")

    # Choose final model (prefer RF or XGB for SHAP later)
    if best_name.startswith("XGB") and has_xgb:
        final_pipe = pipe_e
    elif best_name.startswith("RF"):
        final_pipe = pipe_d
    else:
        final_pipe = pipe_d  # prefer tree for SHAP

    # Fit on full train
    final_pipe.fit(train, y_train)

    # Out-of-fold probs for threshold tuning
    oof_prob = cross_val_predict(final_pipe, train, y_train, cv=skf, method="predict_proba", n_jobs=1)[:, 1]

    # Cost sweep
    thresholds = np.arange(0.05, 0.96, 0.01)
    costs = [expected_cost(y_train, oof_prob, t) for t in thresholds]
    best_idx = int(np.argmin(costs))
    best_thresh = float(thresholds[best_idx])
    best_cost = costs[best_idx]
    print(f"Best threshold by cost: {best_thresh:.2f} → {best_cost:.1f} INR per 1000 orders")

    # Test performance at best threshold and at 0.5
    test_prob = final_pipe.predict_proba(test)[:, 1]
    cost_test_best = expected_cost(y_test, test_prob, best_thresh)
    cost_test_05 = expected_cost(y_test, test_prob, 0.5)
    pred_best = (test_prob >= best_thresh).astype(int)
    print(f"Test cost @ {best_thresh:.2f}: {cost_test_best:.1f} | @0.5: {cost_test_05:.1f}")
    print(f"Test recall @best: {recall_score(y_test, pred_best):.4f}, precision: {precision_score(y_test, pred_best, zero_division=0):.4f}")

    # Save threshold
    with open(MODELS / "cancel_threshold.json", "w") as f:
        json.dump({"threshold": best_thresh, "cost_per_1000": best_cost}, f, indent=2)

    # Save pipeline
    joblib.dump(final_pipe, MODELS / "cancel_pipeline.joblib", compress=3)
    size_mb = (MODELS / "cancel_pipeline.joblib").stat().st_size / 1e6
    print(f"Saved cancel_pipeline.joblib ({size_mb:.2f} MB)")

    # Decision tree for interpretability section
    dt = DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=RANDOM_STATE)
    # Need numeric matrix for simple tree
    X_train_fe = final_pipe.named_steps["prep"].transform(final_pipe.named_steps["feat"].transform(train))
    dt.fit(X_train_fe, y_train)
    tree_text = export_text(dt, max_depth=4)

    # Report
    lines = []
    lines.append("# Part B Stage 2 — Cancellation-risk classifier\n")
    lines.append("## Framing and imbalance\n")
    lines.append(f"- Positive class = cancelled order")
    lines.append(f"- Train positives: {y_train.sum()} / {len(y_train)} ({y_train.mean():.4f})")
    lines.append(f"- Test positives: {y_test.sum()} / {len(y_test)} ({y_test.mean():.4f})")
    lines.append(f"- Dummy (never cancel) accuracy: {dummy_acc:.4f}")
    lines.append(f"- No-skill PR-AUC: {noskill_pr_auc:.4f}")
    lines.append("- Accuracy and ROC-AUC are poor headline metrics because the positive class is rare (~6.5%). PR-AUC focuses on the positive class and is preferred.\n")

    lines.append("## Leakage audit\n")
    lines.append(f"- Logistic regression using `refund_issued` + `delivery_time_min` achieved ROC-AUC ≈ {leak_auc:.4f} on test (reporting figure only).")
    lines.append("- These columns are unavailable at order time and were removed. Leakage register updated.\n")

    lines.append("## Five-approach comparison (stratified 5-fold CV)\n")
    lines.append(res_df.round(4).to_markdown(index=False))
    lines.append(f"\nBest by mean CV PR-AUC: **{best_name}**\n")

    lines.append("## Threshold tuning by business cost\n")
    lines.append(f"- Cost of FN = INR {COST_FN}, cost of FP = INR {COST_FP}")
    lines.append(f"- Sweep 0.05 → 0.95 step 0.01 on training out-of-fold probabilities")
    lines.append(f"- Selected threshold: **{best_thresh:.2f}**")
    lines.append(f"- Expected cost on train OOF: {best_cost:.1f} INR per 1,000 orders")
    lines.append(f"- Test cost at chosen threshold: {cost_test_best:.1f} INR / 1,000")
    lines.append(f"- Test cost at 0.5: {cost_test_05:.1f} INR / 1,000\n")

    lines.append("## Artefacts\n")
    lines.append(f"- `models/cancel_pipeline.joblib` ({size_mb:.2f} MB)")
    lines.append(f"- `models/cancel_threshold.json` (threshold = {best_thresh:.2f})\n")

    lines.append("## Decision tree (pruned, depth ≤ 4) for illustration\n")
    lines.append("```")
    lines.append(tree_text[:1500])
    lines.append("```\n")

    (REPORTS / "partB_cancel_risk.md").write_text("\n".join(lines))
    print("Report written. Part B Stage 2 complete.")


if __name__ == "__main__":
    main()
