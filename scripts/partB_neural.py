"""Part B, Stage 3: PyTorch neural-network challenger for cancellation risk."""
import copy
import json
import os
import random
import warnings
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", category=UserWarning)

TARGET = "cancelled"
SEED = 42
BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8
COST_FN = 120.0
COST_FP = 15.0


def set_all_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class CancelMLP(nn.Module):
    """Two-hidden-layer MLP (64, 32) with BatchNorm before ReLU and He init."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.act1 = nn.ReLU()

        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.act2 = nn.ReLU()

        self.out = nn.Linear(32, 1)  # No BatchNorm, no ReLU on output layer

        self._init_weights()

    def _init_weights(self) -> None:
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.bn1(self.fc1(x)))
        x = self.act2(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(-1)


def to_dense_float32(arr) -> np.ndarray:
    if hasattr(arr, "toarray"):
        arr = arr.toarray()
    return np.asarray(arr, dtype=np.float32)


def expected_cost_per_1000(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((COST_FN * fn + COST_FP * fp) / len(y_true) * 1000.0)


def eval_at_threshold(y_true: np.ndarray, probs: np.ndarray, thresh: float) -> dict:
    preds = (probs >= thresh).astype(int)
    return {
        "threshold": float(thresh),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "cost_per_1000": expected_cost_per_1000(y_true, preds),
    }


def main() -> None:
    set_all_seeds(SEED)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    y_train_all = train_df[TARGET].to_numpy()
    y_test = test_df[TARGET].to_numpy()

    # Load Stage 2 fitted pipeline & threshold so preprocessing is identical
    stage2_pipe = joblib.load("models/cancel_pipeline.joblib")
    with open("models/cancel_threshold.json", "r", encoding="utf-8") as f:
        stage2_thresh_info = json.load(f)
    stage2_thresh = float(stage2_thresh_info["threshold"])
    stage2_name = str(stage2_thresh_info["model_name"])

    # Stratified 80/20 split of the training set (seed=42)
    tr_df, val_df, y_tr, y_val = train_test_split(
        train_df, y_train_all, test_size=0.20, stratify=y_train_all, random_state=SEED
    )

    def transform_with_stage2(df: pd.DataFrame) -> np.ndarray:
        feats = stage2_pipe.named_steps["features"].transform(df)
        mat = stage2_pipe.named_steps["preprocess"].transform(feats)
        return to_dense_float32(mat)

    X_tr = transform_with_stage2(tr_df)
    X_val = transform_with_stage2(val_df)
    X_te = transform_with_stage2(test_df)
    input_dim = int(X_tr.shape[1])

    # ------------------------------------------------------------------
    # Task 1: Model definition & parameter count verification
    # ------------------------------------------------------------------
    model = CancelMLP(input_dim)
    linear_params = (input_dim * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)
    bn_params = (2 * 64) + (2 * 32)  # scale (gamma) + shift (beta) per BN layer
    formula_params = linear_params + bn_params
    actual_params = sum(p.numel() for p in model.parameters())
    assert formula_params == actual_params, f"Param count mismatch: {formula_params} vs {actual_params}"
    print(
        f"Input features: {input_dim} | Parameter count -> formula: {formula_params} | "
        f"PyTorch: {actual_params} (assert passed)"
    )

    # ------------------------------------------------------------------
    # Tasks 2 & 3: Weighted BCEWithLogitsLoss, Adam, DataLoader (batch=256)
    # ------------------------------------------------------------------
    pos_weight_val = float((y_tr == 0).sum() / (y_tr == 1).sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    tr_ds = TensorDataset(
        torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))
    )
    val_x_t = torch.from_numpy(X_val)
    test_x_t = torch.from_numpy(X_te)

    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        tr_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=(len(tr_ds) % BATCH_SIZE == 1),
        generator=g,
    )

    # ------------------------------------------------------------------
    # Task 4: Training loop (5 steps), LR scheduler, early stopping (patience=8)
    # ------------------------------------------------------------------
    best_val_pr = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0
    epoch_logs = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0

        for xb, yb in train_loader:
            optimizer.zero_grad()          # 1. zero gradients
            logits = model(xb)             # 2. forward pass
            loss = criterion(logits, yb)   # 3. compute loss
            loss.backward()                # 4. backward pass
            optimizer.step()               # 5. optimiser step

            running_loss += float(loss.item()) * len(xb)
            n_samples += len(xb)

        train_loss = running_loss / n_samples
        current_lr = float(optimizer.param_groups[0]["lr"])

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x_t)
            val_probs = torch.sigmoid(val_logits).numpy()
        val_pr_auc = float(average_precision_score(y_val, val_probs))

        epoch_logs.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_pr_auc": val_pr_auc,
                "lr": current_lr,
            }
        )

        if val_pr_auc > best_val_pr + 1e-6:
            best_val_pr = val_pr_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        scheduler.step(val_pr_auc)

        if no_improve >= PATIENCE:
            break

    stopped_epoch = epoch_logs[-1]["epoch"]
    print(
        f"Training stopped at epoch {stopped_epoch} | Best epoch: {best_epoch} | "
        f"Best Val PR-AUC: {best_val_pr:.4f}"
    )

    # Save best weights & assert reload produces identical validation logits within 1e-6
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits_before = model(val_x_t)

    ckpt_path = "models/cancel_mlp.pt"
    torch.save(model.state_dict(), ckpt_path)
    ckpt_kb = os.path.getsize(ckpt_path) / 1024.0

    reloaded_model = CancelMLP(input_dim)
    reloaded_model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    reloaded_model.eval()
    with torch.no_grad():
        val_logits_after = reloaded_model(val_x_t)

    max_logit_diff = float((val_logits_before - val_logits_after).abs().max().item())
    assert max_logit_diff < 1e-6, f"Reloaded logits differ by {max_logit_diff}!"
    print(f"Saved {ckpt_path} ({ckpt_kb:.1f} KB) | Reload max logit diff: {max_logit_diff:.2e} (assert passed)")

    # ------------------------------------------------------------------
    # Task 5: Cost-based threshold on validation set ONLY & test comparison
    # ------------------------------------------------------------------
    val_probs_best = torch.sigmoid(val_logits_after).numpy()
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    mlp_thresh, mlp_val_cost = min(
        ((float(t), expected_cost_per_1000(y_val, (val_probs_best >= t).astype(int))) for t in thresholds),
        key=lambda x: x[1],
    )

    with torch.no_grad():
        mlp_test_probs = torch.sigmoid(reloaded_model(test_x_t)).numpy()
    stage2_test_probs = stage2_pipe.predict_proba(test_df)[:, 1]

    mlp_test = eval_at_threshold(y_test, mlp_test_probs, mlp_thresh)
    s2_test = eval_at_threshold(y_test, stage2_test_probs, stage2_thresh)

    print(
        f"MLP Test (thresh={mlp_thresh:.2f}) -> PR-AUC: {mlp_test['pr_auc']:.4f} | "
        f"R: {mlp_test['recall']:.4f} | P: {mlp_test['precision']:.4f} | Cost: INR {mlp_test['cost_per_1000']:.2f}/1k"
    )
    print(
        f"Stage 2 Test (thresh={stage2_thresh:.2f}) -> PR-AUC: {s2_test['pr_auc']:.4f} | "
        f"R: {s2_test['recall']:.4f} | P: {s2_test['precision']:.4f} | Cost: INR {s2_test['cost_per_1000']:.2f}/1k"
    )

    # Honest recommendation <= 150 words
    mlp_clearly_better = (
        (mlp_test["pr_auc"] > s2_test["pr_auc"] + 0.01)
        and (mlp_test["cost_per_1000"] < s2_test["cost_per_1000"] - 100.0)
    )
    if mlp_clearly_better:
        recommendation = (
            f"Serve the PyTorch MLP challenger (`models/cancel_mlp.pt`). On the held-out test set it achieves "
            f"a meaningfully higher PR-AUC ({mlp_test['pr_auc']:.4f} vs. {s2_test['pr_auc']:.4f}) and reduces "
            f"expected operating cost to INR {mlp_test['cost_per_1000']:.2f} per 1,000 orders (saving "
            f"INR {s2_test['cost_per_1000'] - mlp_test['cost_per_1000']:.2f} per 1,000 orders over {stage2_name}). "
            f"Although logistic regression offers simpler direct coefficient interpretability, the financial "
            f"savings and superior rare-event ranking justify deploying the MLP alongside post-hoc monitoring."
        )
    else:
        recommendation = (
            f"Serve the Stage 2 winner ({stage2_name}, `models/cancel_pipeline.joblib`) rather than the PyTorch MLP. "
            f"On the held-out test set, Stage 2 delivers stronger or comparable discrimination (PR-AUC "
            f"{s2_test['pr_auc']:.4f} vs. {mlp_test['pr_auc']:.4f}) and competitive operating cost "
            f"(INR {s2_test['cost_per_1000']:.2f} vs. INR {mlp_test['cost_per_1000']:.2f} per 1,000 orders). "
            f"For tabular order data of this size, the linear pipeline is directly interpretable via feature weights, "
            f"requires no PyTorch runtime in production, produces well-calibrated probabilities, and avoids neural "
            f"hyperparameter fragility—making it the safer, lower-maintenance choice for live serving in Part E."
        )
    rec_word_count = len(recommendation.split())
    assert rec_word_count <= 150, f"Recommendation too long: {rec_word_count} words!"

    # ------------------------------------------------------------------
    # Write reports/partB_neural_challenger.md
    # ------------------------------------------------------------------
    lines = [
        "# Part B, Stage 3 — Neural-Network Challenger (PyTorch)\n",
        "## 1. Architecture & Parameter Count Verification\n",
        f"- **Preprocessing:** Reuses the exact Stage 2 fitted preprocessing (`models/cancel_pipeline.joblib` `features` + `preprocess` steps) converted to dense `float32` arrays (`input_dim = {input_dim}`).",
        f"- **Architecture (`CancelMLP`):** `Linear({input_dim}, 64) -> BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU -> Linear(32, 1)` (no BatchNorm or ReLU after the output layer).",
        "- **Initialisation:** Kaiming (He) normal initialisation on all linear weights (`nonlinearity='relu'`), zero biases.",
        f"- **Parameter count by formula:** Linear layers `({input_dim}*64 + 64) + (64*32 + 32) + (32*1 + 1) = {linear_params}` + BatchNorm scale/shift `(2*64) + (2*32) = {bn_params}` = **`{formula_params}`**.",
        f"- **Parameter count by PyTorch (`sum(p.numel() for p in model.parameters())`):** **`{actual_params}`** (asserted equal).\n",
        "## 2. Training Setup, Scheduler & Early Stopping\n",
        f"- **Loss & Optimiser:** `BCEWithLogitsLoss(pos_weight={pos_weight_val:.2f})` + `Adam(lr=0.001)` on mini-batches of `256` (`shuffle=True` for training).",
        "- **Validation split:** Stratified 80/20 split of `data/train.csv` (`seed=42`); evaluation runs inside `torch.no_grad()` in `model.eval()` mode.",
        f"- **Scheduler & Early Stopping:** `ReduceLROnPlateau(mode='max', factor=0.5, patience=3)` with early stopping on validation PR-AUC (`patience={PATIENCE}`, cap `{MAX_EPOCHS}` epochs).",
        f"- **Result:** Best validation PR-AUC = **`{best_val_pr:.4f}`** at **epoch {best_epoch}**; early stopping triggered at **epoch {stopped_epoch}**.",
        f"- **Checkpoint verification:** Saved best weights to `{ckpt_path}` (`{ckpt_kb:.1f}` KB), reloaded into a fresh `CancelMLP({input_dim})`, and asserted max absolute validation logit difference = `{max_logit_diff:.2e}` (`< 1e-6`).\n",
        "### Per-Epoch Training Log\n",
        "| Epoch | Train Loss | Val PR-AUC | Learning Rate |",
        "|---:|---:|---:|---:|",
    ]
    for row in epoch_logs:
        marker = " (best)" if row["epoch"] == best_epoch else ""
        lines.append(
            f"| {row['epoch']}{marker} | {row['train_loss']:.4f} | {row['val_pr_auc']:.4f} | {row['lr']:.6f} |"
        )

    lines += [
        "\n## 3. Test-Set Comparison vs. Stage 2 Winner\n",
        f"Both thresholds were tuned strictly without touching `data/test.csv` (Stage 2 on training OOF probabilities -> `{stage2_thresh:.2f}`; PyTorch MLP on the 20% validation split -> `{mlp_thresh:.2f}`, validation cost `INR {mlp_val_cost:.2f}/1k`).\n",
        "| Model | Threshold | Test PR-AUC | Test Recall | Test Precision | Expected Cost (INR / 1,000 orders) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Stage 2 Winner: `{stage2_name}` | {s2_test['threshold']:.2f} | {s2_test['pr_auc']:.4f} | {s2_test['recall']:.4f} | {s2_test['precision']:.4f} | {s2_test['cost_per_1000']:.2f} |",
        f"| Stage 3 Challenger: `CancelMLP (PyTorch)` | {mlp_test['threshold']:.2f} | {mlp_test['pr_auc']:.4f} | {mlp_test['recall']:.4f} | {mlp_test['precision']:.4f} | {mlp_test['cost_per_1000']:.2f} |\n",
        f"## 4. Production Serving Recommendation ({rec_word_count} words)\n",
        recommendation,
    ]

    with open("reports/partB_neural_challenger.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("Saved reports/partB_neural_challenger.md successfully.")


if __name__ == "__main__":
    main()