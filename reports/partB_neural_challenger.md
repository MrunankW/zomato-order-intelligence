# Part B, Stage 3 — Neural-Network Challenger (PyTorch)

## 1. Architecture & Parameter Count Verification

- **Preprocessing:** Reuses the exact Stage 2 fitted preprocessing (`models/cancel_pipeline.joblib` `features` + `preprocess` steps) converted to dense `float32` arrays (`input_dim = 31`).
- **Architecture (`CancelMLP`):** `Linear(31, 64) -> BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU -> Linear(32, 1)` (no BatchNorm or ReLU after the output layer).
- **Initialisation:** Kaiming (He) normal initialisation on all linear weights (`nonlinearity='relu'`), zero biases.
- **Parameter count by formula:** Linear layers `(31*64 + 64) + (64*32 + 32) + (32*1 + 1) = 4161` + BatchNorm scale/shift `(2*64) + (2*32) = 192` = **`4353`**.
- **Parameter count by PyTorch (`sum(p.numel() for p in model.parameters())`):** **`4353`** (asserted equal).

## 2. Training Setup, Scheduler & Early Stopping

- **Loss & Optimiser:** `BCEWithLogitsLoss(pos_weight=14.28)` + `Adam(lr=0.001)` on mini-batches of `256` (`shuffle=True` for training).
- **Validation split:** Stratified 80/20 split of `data/train.csv` (`seed=42`); evaluation runs inside `torch.no_grad()` in `model.eval()` mode.
- **Scheduler & Early Stopping:** `ReduceLROnPlateau(mode='max', factor=0.5, patience=3)` with early stopping on validation PR-AUC (`patience=8`, cap `60` epochs).
- **Result:** Best validation PR-AUC = **`0.2878`** at **epoch 20**; early stopping triggered at **epoch 28**.
- **Checkpoint verification:** Saved best weights to `models/cancel_mlp.pt` (`23.4` KB), reloaded into a fresh `CancelMLP(31)`, and asserted max absolute validation logit difference = `0.00e+00` (`< 1e-6`).

### Per-Epoch Training Log

| Epoch | Train Loss | Val PR-AUC | Learning Rate |
|---:|---:|---:|---:|
| 1 | 1.3429 | 0.1730 | 0.001000 |
| 2 | 1.1878 | 0.2027 | 0.001000 |
| 3 | 1.1352 | 0.2234 | 0.001000 |
| 4 | 1.0982 | 0.2367 | 0.001000 |
| 5 | 1.0682 | 0.2502 | 0.001000 |
| 6 | 1.0389 | 0.2663 | 0.001000 |
| 7 | 1.0215 | 0.2675 | 0.001000 |
| 8 | 0.9975 | 0.2751 | 0.001000 |
| 9 | 0.9836 | 0.2749 | 0.001000 |
| 10 | 0.9695 | 0.2774 | 0.001000 |
| 11 | 0.9587 | 0.2870 | 0.001000 |
| 12 | 0.9433 | 0.2824 | 0.001000 |
| 13 | 0.9253 | 0.2863 | 0.001000 |
| 14 | 0.9155 | 0.2810 | 0.001000 |
| 15 | 0.9031 | 0.2798 | 0.001000 |
| 16 | 0.8908 | 0.2802 | 0.000500 |
| 17 | 0.8785 | 0.2837 | 0.000500 |
| 18 | 0.8722 | 0.2860 | 0.000500 |
| 19 | 0.8683 | 0.2875 | 0.000500 |
| 20 (best) | 0.8642 | 0.2878 | 0.000500 |
| 21 | 0.8599 | 0.2816 | 0.000500 |
| 22 | 0.8526 | 0.2864 | 0.000500 |
| 23 | 0.8456 | 0.2827 | 0.000500 |
| 24 | 0.8369 | 0.2833 | 0.000500 |
| 25 | 0.8318 | 0.2813 | 0.000250 |
| 26 | 0.8262 | 0.2801 | 0.000250 |
| 27 | 0.8227 | 0.2826 | 0.000250 |
| 28 | 0.8163 | 0.2787 | 0.000250 |

## 3. Test-Set Comparison vs. Stage 2 Winner

Both thresholds were tuned strictly without touching `data/test.csv` (Stage 2 on training OOF probabilities -> `0.10`; PyTorch MLP on the 20% validation split -> `0.61`, validation cost `INR 5470.22/1k`).

| Model | Threshold | Test PR-AUC | Test Recall | Test Precision | Expected Cost (INR / 1,000 orders) |
|---|---:|---:|---:|---:|---:|
| Stage 2 Winner: `(a) LogisticRegression (default)` | 0.10 | 0.3360 | 0.5987 | 0.2166 | 5292.64 |
| Stage 3 Challenger: `CancelMLP (PyTorch)` | 0.61 | 0.2786 | 0.5732 | 0.2055 | 5543.48 |

## 4. Production Serving Recommendation (83 words)

Serve the Stage 2 winner ((a) LogisticRegression (default), `models/cancel_pipeline.joblib`) rather than the PyTorch MLP. On the held-out test set, Stage 2 delivers stronger or comparable discrimination (PR-AUC 0.3360 vs. 0.2786) and competitive operating cost (INR 5292.64 vs. INR 5543.48 per 1,000 orders). For tabular order data of this size, the linear pipeline is directly interpretable via feature weights, requires no PyTorch runtime in production, produces well-calibrated probabilities, and avoids neural hyperparameter fragility—making it the safer, lower-maintenance choice for live serving in Part E.
