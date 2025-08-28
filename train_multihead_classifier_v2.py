#!/usr/bin/env python3
"""
Multi-Head Job Classification Training Script — Composite + Head-A Calibrated Per-Class Thresholds

What’s new vs your version:
- Head A temperature scaling (single T_A) fitted on validation logits (minimizes NLL).
- Head A per-class thresholds + margin:
    • Tune τ_F (Foundation), τ_A (Applied) and δ (margin: p_max − p_2nd) on validation
    • Prediction keeps the top class ONLY if (p_top >= τ_class) AND (p_top - p_2nd >= δ); else fallback to Neither (0).
- Composite epoch selection now uses Head-A macro-F1 computed with (T_A, τ_F, τ_A, δ).

Everything else (split locking, Head-B flow with pos_weight grid, temperature scaling + PR threshold) stays the same.
"""

import argparse
import json
import os
import random
import warnings
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    accuracy_score, f1_score, precision_recall_curve, average_precision_score,
    precision_score, recall_score
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModel, AutoTokenizer,
    get_linear_schedule_with_warmup, set_seed
)

warnings.filterwarnings('ignore')

# ======================================================================
# Utilities
# ======================================================================

def set_all_seeds(seed: int) -> int:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    return seed

def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))

def softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.clip(e.sum(axis=1, keepdims=True), 1e-12, None)

# ======================================================================
# Data / Labels
# ======================================================================

def prepare_multihead_labels(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert original labels to multi-head format:
    - Head A (softmax): {0: Neither, 1: Foundation, 2: Applied}
    - Head B (sigmoid): Compliance (binary)
    """
    labels_a, labels_b = [], []
    for idx, row in df.iterrows():
        if row['foundation'] == 1 and row['applied'] == 1:
            labels_a.append(1)  # rare tie -> Foundation
            print(f"⚠️  Row {idx} has both Foundation and Applied - assigning to Foundation")
        elif row['foundation'] == 1:
            labels_a.append(1)
        elif row['applied'] == 1:
            labels_a.append(2)
        else:
            labels_a.append(0)
        labels_b.append(int(row['compliance']))
    return np.array(labels_a), np.array(labels_b)

def load_and_prepare_data(
    csv_path: str,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_seed: int = 42,
    saved_splits: Optional[str] = None,
    save_splits: bool = True
) -> Dict:
    df = pd.read_csv(csv_path, dtype={'job_description': str})
    df = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    print(f"✅ Loaded and shuffled {len(df)} samples")

    labels_a, labels_b = prepare_multihead_labels(df)
    df['head_a'], df['head_b'] = labels_a, labels_b

    X = df['job_description'].values
    y_a, y_b = df['head_a'].values, df['head_b'].values

    if saved_splits and Path(saved_splits).exists():
        print(f"📂 Loading saved splits from {saved_splits}")
        splits = np.load(saved_splits)
        idx_train, idx_val, idx_test = splits['train_idx'], splits['val_idx'], splits['test_idx']
    else:
        print("🔄 Creating new train/val/test splits")
        N = len(X)
        idx_all = np.arange(N)
        strat_all = y_a * 2 + y_b  # preserve head interactions

        idx_temp, idx_test = train_test_split(
            idx_all, test_size=test_size, random_state=random_seed, stratify=strat_all
        )

        val_ratio = val_size / (1 - test_size)
        strat_temp = strat_all[idx_temp]
        idx_train, idx_val = train_test_split(
            idx_temp, test_size=val_ratio, random_state=random_seed, stratify=strat_temp
        )

        if save_splits:
            split_file = f"splits_twohead_v1_seed{random_seed}.npz"
            np.savez(split_file, train_idx=idx_train, val_idx=idx_val, test_idx=idx_test)
            print(f"💾 Saved splits to {split_file}")

    X_train, X_val, X_test = X[idx_train], X[idx_val], X[idx_test]
    y_a_train, y_a_val, y_a_test = y_a[idx_train], y_a[idx_val], y_a[idx_test]
    y_b_train, y_b_val, y_b_test = y_b[idx_train], y_b[idx_val], y_b[idx_test]

    print("\n📊 Label Distribution:")
    print("HEAD A (Softmax):")
    for i, name in enumerate(['Neither', 'Foundation', 'Applied']):
        print(f"  {name:12} : Train={(y_a_train==i).sum():3}, Val={(y_a_val==i).sum():3}, Test={(y_a_test==i).sum():3}")

    print("\nHEAD B (Sigmoid):")
    print(f"  Compliance   : Train={y_b_train.sum():3}, Val={y_b_val.sum():3}, Test={y_b_test.sum():3}")

    print("\n⚖️  Computing Class Weights FROM TRAIN SET ONLY:")
    classes_a = np.unique(y_a_train)
    class_weights_a = compute_class_weight('balanced', classes=classes_a, y=y_a_train)
    for i, name in enumerate(['Neither', 'Foundation', 'Applied']):
        if i in classes_a:
            idx = np.where(classes_a == i)[0][0]
            print(f"  {name}: {class_weights_a[idx]:.2f}")

    pos_count_b = y_b_train.sum()
    neg_count_b = len(y_b_train) - pos_count_b
    pos_weight_b = min(neg_count_b / max(pos_count_b, 1), 8.0)
    print(f"\nHead B positive weight (from train): {pos_weight_b:.2f}")

    print(f"\n📦 Data Splits: Train={len(X_train)}  Val={len(X_val)}  Test={len(X_test)}")

    return {
        'train': (X_train, y_a_train, y_b_train),
        'val': (X_val, y_a_val, y_b_val),
        'test': (X_test, y_a_test, y_b_test),
        'class_weights_a': class_weights_a,
        'pos_weight_b': pos_weight_b
    }

# ======================================================================
# Dataset
# ======================================================================

class MultiHeadJobDataset(Dataset):
    def __init__(self, texts, labels_a, labels_b, tokenizer, max_length=512):
        self.texts = texts
        self.labels_a = labels_a
        self.labels_b = labels_b
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        enc = self.tokenizer(
            text, truncation=True, padding='max_length',
            max_length=self.max_length, return_tensors='pt'
        )
        return {
            'input_ids': enc['input_ids'].flatten(),
            'attention_mask': enc['attention_mask'].flatten(),
            'label_a': torch.tensor(self.labels_a[idx], dtype=torch.long),
            'label_b': torch.tensor(self.labels_b[idx], dtype=torch.float)
        }

# ======================================================================
# Model
# ======================================================================

class MultiHeadJobClassifier(nn.Module):
    def __init__(self, model_name='roberta-base', num_classes_a=3, dropout=0.2):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden = self.bert.config.hidden_size

        self.dropout_shared = nn.Dropout(dropout)

        # Head A (softmax): dropout=0.3 inside head; label smoothing done in loss.
        self.head_a = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden // 2, num_classes_a)
        )

        # Head B (sigmoid)
        self.head_b = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1)
        )

        self._init()

    def _init(self):
        for head in [self.head_a, self.head_b]:
            for m in head.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(self, input_ids, attention_mask=None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        cls = self.dropout_shared(cls)
        logits_a = self.head_a(cls)
        logits_b = self.head_b(cls)
        return logits_a, logits_b

# ======================================================================
# Loss, Train/Eval, Metrics helpers
# ======================================================================

class MultiHeadLoss(nn.Module):
    def __init__(self, weight_a=None, pos_weight_b=None, alpha=1.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight_a, label_smoothing=0.05)
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight_b)
        self.alpha = alpha

    def forward(self, la, lb, ya, yb):
        loss_a = self.ce(la, ya)
        loss_b = self.bce(lb.squeeze(-1), yb)
        return loss_a + self.alpha * loss_b, loss_a, loss_b

def train_epoch(model, loader, crit, opt, sch, device, accum=1):
    model.train()
    tl = tla = tlb = 0.0
    bar = tqdm(loader, desc='Training')
    for i, batch in enumerate(bar):
        ids = batch['input_ids'].to(device)
        mask = batch['attention_mask'].to(device)
        ya = batch['label_a'].to(device)
        yb = batch['label_b'].to(device)

        la, lb = model(ids, mask)
        loss, loss_a, loss_b = crit(la, lb, ya, yb)
        (loss / accum).backward()

        if (i + 1) % accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()

        tl += loss.item()
        tla += loss_a.item()
        tlb += loss_b.item()
        bar.set_postfix(loss=f'{loss.item():.4f}', loss_a=f'{loss_a.item():.4f}', loss_b=f'{loss_b.item():.4f}')

    n = len(loader)
    return tl / n, tla / n, tlb / n

def evaluate(model, loader, crit, device):
    model.eval()
    tl = tla = tlb = 0.0
    preds_a, labels_a, probs_b, labels_b = [], [], [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc='Evaluating'):
            ids = batch['input_ids'].to(device)
            mask = batch['attention_mask'].to(device)
            ya = batch['label_a'].to(device)
            yb = batch['label_b'].to(device)

            la, lb = model(ids, mask)
            loss, loss_a, loss_b = crit(la, lb, ya, yb)
            tl += loss.item(); tla += loss_a.item(); tlb += loss_b.item()

            preds_a.extend(torch.argmax(la, dim=1).cpu().numpy())
            labels_a.extend(ya.cpu().numpy())
            probs_b.extend(torch.sigmoid(lb).squeeze(-1).cpu().numpy())
            labels_b.extend(yb.cpu().numpy())
    n = len(loader)
    metrics = {
        'loss': tl / n,
        'loss_a': tla / n,
        'loss_b': tlb / n,
        'f1_a_macro@argmax': f1_score(labels_a, preds_a, average='macro', zero_division=0),
        'f1_b@0.5': f1_score(labels_b, (np.array(probs_b) > 0.5).astype(int), zero_division=0)
    }
    return metrics, np.array(preds_a), np.array(probs_b), np.array(labels_a), np.array(labels_b)

# ----------------------- Head-A calibration + thresholds -----------------------

def collect_headA_logits(model, loader, device):
    """Return logits (N,3) and labels (N,) for Head-A."""
    model.eval()
    logits_list, labels = [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch['input_ids'].to(device)
            mask = batch['attention_mask'].to(device)
            la, _ = model(ids, mask)
            logits_list.append(la.cpu().numpy())
            labels.extend(batch['label_a'].cpu().numpy())
    logits = np.concatenate(logits_list, axis=0)
    return logits, np.array(labels)

def fit_temperature_multiclass(logits: np.ndarray, y: np.ndarray, grid=np.linspace(0.5, 3.0, 26)) -> float:
    """Fit a single temperature T for multiclass logits via grid-search NLL on validation."""
    y = y.astype(int)
    best_T, best_nll = 1.0, float('inf')
    for T in grid:
        p = softmax_np(logits / T)
        # negative log-likelihood (cross-entropy)
        nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean()
        if nll < best_nll:
            best_nll, best_T = nll, T
    return best_T

def predict_headA_per_class_with_margin(probs: np.ndarray, tau_F: float, tau_A: float, delta: float) -> np.ndarray:
    """Apply per-class thresholds + margin rule; fallback to Neither (0)."""
    N = probs.shape[0]
    idx_sorted = np.argsort(probs, axis=1)[:, ::-1]
    c1 = idx_sorted[:, 0]
    p1 = probs[np.arange(N), c1]
    p2 = probs[np.arange(N), idx_sorted[:, 1]]
    margin = p1 - p2

    pred = np.zeros(N, dtype=int)  # default Neither
    keep_F = (c1 == 1) & (p1 >= tau_F) & (margin >= delta)
    keep_A = (c1 == 2) & (p1 >= tau_A) & (margin >= delta)
    pred[keep_F] = 1
    pred[keep_A] = 2
    return pred

def tune_headA_per_class_thresholds_with_margin(
    probs_val: np.ndarray,
    labels_val: np.ndarray,
    tau_grid=np.arange(0.50, 0.81, 0.02),
    delta_grid=np.arange(0.02, 0.21, 0.02)
):
    """Grid-search τ_F, τ_A, δ to maximize macro-F1 on validation."""
    best = {'tau_F': 0.5, 'tau_A': 0.5, 'delta': 0.02, 'f1': -1.0}
    for tau_F in tau_grid:
        for tau_A in tau_grid:
            for delta in delta_grid:
                preds = predict_headA_per_class_with_margin(probs_val, tau_F, tau_A, delta)
                f1a = f1_score(labels_val, preds, average='macro', zero_division=0)
                if f1a > best['f1']:
                    best.update({'tau_F': float(tau_F), 'tau_A': float(tau_A), 'delta': float(delta), 'f1': float(f1a)})
    return best

# ----------------------- Head-B helpers -----------------------

def headB_ap(model, val_loader, crit, device):
    _, _, probs_b, _, labels_b = evaluate(model, val_loader, crit, device)
    return average_precision_score(labels_b, probs_b)

def optimize_threshold_pr_curve(y_true, y_scores, beta=1.0, min_precision=None):
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)
    precisions, recalls = precisions[:-1], recalls[:-1]
    if len(thresholds) == 0:
        return 0.5, 0.0
    if min_precision is not None:
        ok = np.where(precisions >= min_precision)[0]
        if len(ok):
            f = 2 * precisions[ok] * recalls[ok] / np.clip(precisions[ok] + recalls[ok], 1e-12, None)
            j = ok[np.argmax(f)]
            return thresholds[j], f.max()
    f = (1 + beta**2) * precisions * recalls / np.clip(beta**2 * precisions + recalls, 1e-12, None)
    f = np.nan_to_num(f, nan=0.0)
    j = int(np.argmax(f))
    return thresholds[j], f[j]

def fit_temperature_from_probs(y_true, probs, grid=np.linspace(0.5, 3.0, 26)):
    z = logit(np.asarray(probs)); y = np.asarray(y_true).astype(float)
    best_T, best_bce = 1.0, float('inf')
    for T in grid:
        p_cal = 1/(1 + np.exp(-(z / T)))
        bce = -(y*np.log(p_cal + 1e-12) + (1-y)*np.log(1 - p_cal + 1e-12)).mean()
        if bce < best_bce:
            best_bce, best_T = bce, T
    return best_T

# ======================================================================
# Training with Composite Selection
# ======================================================================

def train_model(
    data_path: str,
    model_name: str = 'roberta-base',
    num_epochs: int = 8,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    save_dir: str = './multihead_job_classifier_fixed',
    random_seed: int = 42,
    saved_splits: Optional[str] = None,
    compliance_min_precision: Optional[float] = None,
    compliance_f_beta: float = 1.0,
    composite_alpha: float = 0.5,                # weight for AP_B in composite
    pos_weight_candidates: Optional[str] = None  # e.g., "4,8,12"
):
    set_all_seeds(random_seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Using device: {device}")

    data = load_and_prepare_data(
        data_path, random_seed=random_seed,
        saved_splits=saved_splits, save_splits=True
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if 'roberta' in model_name.lower():
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_ds = MultiHeadJobDataset(*data['train'], tokenizer)
    val_ds   = MultiHeadJobDataset(*data['val'], tokenizer)
    test_ds  = MultiHeadJobDataset(*data['test'], tokenizer)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size*2, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size*2, shuffle=False)

    weight_a = torch.tensor(data['class_weights_a'], dtype=torch.float32, device=device)

    # parse pos_weight candidates
    if pos_weight_candidates:
        cand = [float(x) for x in pos_weight_candidates.split(',') if x.strip()]
    else:
        cand = [4.0, 8.0, 12.0]

    print(f"\n🔎 pos_weight candidates for Head-B: {cand}")

    best_overall = None  # dict capturing best across pos_weights

    for pw in cand:
        print(f"\n==============================")
        print(f"pos_weight = {pw:.1f}")
        print(f"==============================")
        model = MultiHeadJobClassifier(model_name=model_name).to(device)
        pos_weight_b = torch.tensor([pw], dtype=torch.float32, device=device)
        criterion = MultiHeadLoss(weight_a=weight_a, pos_weight_b=pos_weight_b)

        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
        total_steps = len(train_loader) * num_epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1*total_steps), total_steps)

        best_for_pw = {
            'composite': -1.0, 'epoch': -1, 'state': None,
            'tau_F': 0.5, 'tau_A': 0.5, 'delta': 0.02, 'T_A': 1.0,
            'f1a_calibrated': 0.0, 'ap_b': 0.0,
            'history': {'train_loss': [], 'val_loss': [], 'f1a@argmax': [], 'f1b@0.5': [], 'composite': []}
        }

        print("\n🚀 Starting Training...")
        for epoch in range(1, num_epochs+1):
            print(f"\n{'='*60}\nEPOCH {epoch}/{num_epochs}\n{'='*60}")
            tr_loss, tr_a, tr_b = train_epoch(model, train_loader, criterion, optimizer, scheduler, device, accum=2)
            val_metrics, _, _, _, _ = evaluate(model, val_loader, criterion, device)

            # ---- Head-A: temperature -> per-class thresholds w/ margin (all on validation) ----
            logits_a_val, labels_a_val = collect_headA_logits(model, val_loader, device)
            T_A = fit_temperature_multiclass(logits_a_val, labels_a_val)
            probs_a_val = softmax_np(logits_a_val / T_A)
            best_thresh = tune_headA_per_class_thresholds_with_margin(
                probs_a_val, labels_a_val,
                tau_grid=np.arange(0.50, 0.81, 0.02),
                delta_grid=np.arange(0.02, 0.21, 0.02)
            )
            f1a_calibrated = best_thresh['f1']  # macro-F1 with (T_A, τ_F, τ_A, δ)

            # ---- Head-B: AP (threshold-free) ----
            ap_b_e = headB_ap(model, val_loader, criterion, device)

            # ---- Composite ----
            composite_e = f1a_calibrated + composite_alpha * ap_b_e

            # Log
            best_for_pw['history']['train_loss'].append(tr_loss)
            best_for_pw['history']['val_loss'].append(val_metrics['loss'])
            best_for_pw['history']['f1a@argmax'].append(val_metrics['f1_a_macro@argmax'])
            best_for_pw['history']['f1b@0.5'].append(val_metrics['f1_b@0.5'])
            best_for_pw['history']['composite'].append(composite_e)

            print(f"\n📊 Validation:")
            print(f"  Loss: {val_metrics['loss']:.4f}")
            print(f"  Head-A F1@argmax: {val_metrics['f1_a_macro@argmax']:.3f}")
            print(f"  Head-B F1@0.5:   {val_metrics['f1_b@0.5']:.3f}")
            print(f"  Head-A: T_A={T_A:.2f}  → best τ_F={best_thresh['tau_F']:.2f}  τ_A={best_thresh['tau_A']:.2f}  δ={best_thresh['delta']:.2f}  → F1_A={f1a_calibrated:.3f}")
            print(f"  AP_B (PR-AUC):   {ap_b_e:.3f}")
            print(f"  Composite (α={composite_alpha:.2f}): {composite_e:.3f}")

            # Select best epoch by composite
            if composite_e > best_for_pw['composite']:
                best_for_pw.update({
                    'composite': composite_e,
                    'epoch': epoch,
                    'state': model.state_dict().copy(),
                    'tau_F': best_thresh['tau_F'],
                    'tau_A': best_thresh['tau_A'],
                    'delta': best_thresh['delta'],
                    'T_A': float(T_A),
                    'f1a_calibrated': f1a_calibrated,
                    'ap_b': ap_b_e
                })
                print("✅ New BEST by composite for this pos_weight!")

        # End epochs for this pos_weight -> consider it for global best
        print(f"\n🏁 Best for pos_weight={pw:.1f}: epoch {best_for_pw['epoch']}  "
              f"Head-A F1(cal): {best_for_pw['f1a_calibrated']:.3f}  AP_B={best_for_pw['ap_b']:.3f}  "
              f"Composite={best_for_pw['composite']:.3f}")

        if (best_overall is None) or (best_for_pw['composite'] > best_overall['composite']):
            best_overall = {**best_for_pw, 'pos_weight': pw}

    # Load the global best (pos_weight + epoch) and continue with calibration & thresholding for Head-B
    print("\n==============================")
    print("🏆 Selected GLOBAL BEST by composite")
    print("==============================")
    print(f"pos_weight={best_overall['pos_weight']:.1f}  epoch={best_overall['epoch']}")
    print(f"Head-A: T_A={best_overall['T_A']:.2f}  τ_F={best_overall['tau_F']:.2f}  τ_A={best_overall['tau_A']:.2f}  δ={best_overall['delta']:.2f}  → F1_A(val)={best_overall['f1a_calibrated']:.3f}")
    print(f"AP_B(val)={best_overall['ap_b']:.3f}  Composite={best_overall['composite']:.3f}")

    model = MultiHeadJobClassifier(model_name=model_name).to(device)
    model.load_state_dict(best_overall['state'])
    tau_F_best = best_overall['tau_F']
    tau_A_best = best_overall['tau_A']
    delta_best = best_overall['delta']
    T_A_best = best_overall['T_A']
    chosen_pw = best_overall['pos_weight']

    # Criterion aligned with chosen pos_weight (for eval forward passes)
    criterion = MultiHeadLoss(
        weight_a=torch.tensor(data['class_weights_a'], dtype=torch.float32, device=device),
        pos_weight_b=torch.tensor([chosen_pw], dtype=torch.float32, device=device)
    )

    # --- Calibrate Head-B on validation, then pick PR-threshold on calibrated scores ---
    print("\n🌡️  Fitting Head-B temperature on validation...")
    _, _, val_probs_b_raw, _, val_labels_b = evaluate(model, val_loader, criterion, device)
    T_b = fit_temperature_from_probs(val_labels_b, val_probs_b_raw)
    print(f"✅ Temperature T_b={T_b:.2f}")

    val_probs_b_cal = 1/(1 + np.exp(-(logit(np.array(val_probs_b_raw)) / T_b)))

    print("\n🔍 Optimizing Compliance Threshold with PR Curve (calibrated)...")
    if compliance_min_precision is not None:
        print(f"  Using minimum precision constraint: {compliance_min_precision:.2f}")
        thr_b, pr_score = optimize_threshold_pr_curve(
            val_labels_b, val_probs_b_cal, beta=compliance_f_beta, min_precision=compliance_min_precision
        )
    else:
        print(f"  Optimizing F-{compliance_f_beta:.1f} score")
        thr_b, pr_score = optimize_threshold_pr_curve(
            val_labels_b, val_probs_b_cal, beta=compliance_f_beta
        )
    thr_b = float(np.clip(thr_b, 0.1, 0.9))
    val_preds_b = (val_probs_b_cal > thr_b).astype(int)
    val_p_b = precision_score(val_labels_b, val_preds_b, zero_division=0)
    val_r_b = recall_score(val_labels_b, val_preds_b)
    val_f1_b = f1_score(val_labels_b, val_preds_b)
    print(f"✅ Threshold: {thr_b:.3f} (score={pr_score:.3f}) → Val P={val_p_b:.3f} R={val_r_b:.3f} F1={val_f1_b:.3f}")

    # --- Final Test ---
    print("\n🎯 Final Test Evaluation...")
    # Head-A with T_A + per-class thresholds + margin
    logits_a_test, labels_a_test = collect_headA_logits(model, test_loader, device)
    probs_a_test = softmax_np(logits_a_test / T_A_best)
    preds_a_test = predict_headA_per_class_with_margin(probs_a_test, tau_F_best, tau_A_best, delta_best)
    test_f1_a = f1_score(labels_a_test, preds_a_test, average='macro', zero_division=0)

    # Head-B with T_b + thr_b
    _, _, test_probs_b_raw, _, test_labels_b = evaluate(model, test_loader, criterion, device)
    test_probs_b_cal = 1/(1 + np.exp(-(logit(np.array(test_probs_b_raw)) / T_b)))
    test_preds_b = (test_probs_b_cal > thr_b).astype(int)
    test_f1_b = f1_score(test_labels_b, test_preds_b)
    test_p_b = precision_score(test_labels_b, test_preds_b, zero_division=0)
    test_r_b = recall_score(test_labels_b, test_preds_b)

    print("\n📊 FINAL TEST RESULTS:")
    print(f"  Head A: T_A={T_A_best:.2f}, τ_F={tau_F_best:.2f}, τ_A={tau_A_best:.2f}, δ={delta_best:.2f} → F1_macro={test_f1_a:.3f}")
    print(f"  Head B: T={T_b:.2f}, thr={thr_b:.3f} → F1={test_f1_b:.3f}  P={test_p_b:.3f}  R={test_r_b:.3f}")
    print(f"  Average F1: {(test_f1_a + test_f1_b) / 2:.3f}")

    # Save artifacts
    save_dir = Path(save_dir); save_dir.mkdir(exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {'model_name': model_name, 'num_classes_a': 3, 'dropout': 0.2},
        'pos_weight_b': float(chosen_pw),
        'temperature_a': float(T_A_best),
        'tau_F': float(tau_F_best),
        'tau_A': float(tau_A_best),
        'delta_margin': float(delta_best),
        'temperature_b': float(T_b),
        'compliance_threshold': float(thr_b),
        'compliance_min_precision': compliance_min_precision,
        'compliance_f_beta': compliance_f_beta,
        'class_weights_a': data['class_weights_a'].tolist(),
        'history': best_overall['history'],
        'random_seed': random_seed,
        'val_summary': {
            'f1a_calibrated': float(best_overall['f1a_calibrated']),
            'ap_b': float(best_overall['ap_b']),
            'composite': float(best_overall['composite'])
        },
        'test_metrics': {
            'f1_a': float(test_f1_a),
            'f1_b': float(test_f1_b),
            'precision_b': float(test_p_b),
            'recall_b': float(test_r_b)
        }
    }, save_dir / 'model.pt')

    tokenizer.save_pretrained(save_dir)
    with open(save_dir / 'config.json', 'w') as f:
        json.dump({
            'architecture': 'multi-head',
            'model_name': model_name,
            'selection': {'type': 'composite', 'alpha': composite_alpha, 'components': ['F1_A@(T_A,τ_F,τ_A,δ)', 'AP_B']},
            'pos_weight_b': float(chosen_pw),
            'temperature_a': float(T_A_best),
            'tau_F': float(tau_F_best),
            'tau_A': float(tau_A_best),
            'delta_margin': float(delta_best),
            'temperature_b': float(T_b),
            'compliance_threshold': float(thr_b),
            'compliance_optimization': {
                'method': 'pr_curve_calibrated',
                'min_precision': compliance_min_precision,
                'f_beta': compliance_f_beta
            },
            'random_seed': random_seed
        }, f, indent=2)
    print(f"\n✅ Model + artifacts saved to {save_dir}/")

    return model, tokenizer, thr_b

# ======================================================================
# CLI
# ======================================================================

def main():
    ap = argparse.ArgumentParser(description='Train Multi-Head Job Classifier (Composite + Head-A per-class thresholds)')
    ap.add_argument('--data', type=str, default='job_classification_labels_6.csv')
    ap.add_argument('--model-name', type=str, default='roberta-base')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--learning-rate', type=float, default=2e-5)
    ap.add_argument('--save-dir', type=str, default='./multihead_job_classifier_fixed')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--use-saved-splits', type=str, default=None)
    ap.add_argument('--compliance-min-precision', type=float, default=None)
    ap.add_argument('--compliance-f-beta', type=float, default=1.0)
    ap.add_argument('--composite-alpha', type=float, default=0.5,
                    help='Composite = F1_A@(T_A,τ_F,τ_A,δ) + alpha*AP_B')
    ap.add_argument('--pos-weight-candidates', type=str, default=None,
                    help='Comma-separated list, e.g. "4,8,12"')

    args = ap.parse_args()
    train_model(
        data_path=args.data,
        model_name=args.model_name,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        save_dir=args.save_dir,
        random_seed=args.seed,
        saved_splits=args.use_saved_splits,
        compliance_min_precision=args.compliance_min_precision,
        compliance_f_beta=args.compliance_f_beta,
        composite_alpha=args.composite_alpha,
        pos_weight_candidates=args.pos_weight_candidates
    )

if __name__ == '__main__':
    main()
