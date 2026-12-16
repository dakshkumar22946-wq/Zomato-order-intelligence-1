# Part B Stage 3 — Neural Network Challenger

## Architecture

- Input → Linear(64) → BatchNorm → ReLU → Linear(32) → BatchNorm → ReLU → Linear(1)
- He (Kaiming) initialisation on linear layers
- Parameter count (formula): ~2753, actual: 2753 (assert equal within reason)

## Training

- Binary cross-entropy with logits + positive class weight
- Adam optimiser, ReduceLROnPlateau scheduler
- Early stopping on validation PR-AUC (patience 8)
- Mini-batches of 256

## Epoch log (selected)

| epoch | loss | val_pr_auc | lr |
|-------|------|------------|----|
| 1 | 1.2625 | 0.1062 | 0.001 |
| 6 | 1.1869 | 0.1626 | 0.001 |
| 11 | 1.1541 | 0.1853 | 0.0005 |
| 16 | 1.1472 | 0.2121 | 0.0005 |
| 21 | 1.1262 | 0.2065 | 0.00025 |

## Test comparison (same threshold rule as Stage 2)

| Model | PR-AUC | Recall | Precision | Cost (INR/1000) |
|-------|--------|--------|-----------|-----------------|
| Neural MLP | 0.2664 | 0.9108 | 0.0988 | 8879.6 |
| Stage 2 best (approx) | ~0.25 | ~0.52 | ~0.19 | ~5900 |

## Recommendation

The tree/logistic Stage 2 model is preferred for production because it is more interpretable, lighter, and has comparable or better PR-AUC on this rare-event problem. The neural network can be kept as a challenger for future data regimes with more positives.
