#!/usr/bin/env python3
"""
Multi-Head Job Classification — Head-A ≥ 0.80 Focused Version

Major changes vs your last script:
1) Epoch selection by Head-A ONLY, using an inner validation split to cut overfitting:
   - Split the validation set into val_tune (60%) and val_score (40%) stratified by Head-A labels.
   - For each epoch: fit T_A and tune (τ_F, τ_A, δ) on val_tune; score Head-A macro-F1 on val_score.
   - Keep the Top-K epochs by this out-of-sample Head-A score (default K=3) for ensembling.

2) Head-A ensembling:
   - Average logits from the Top-K epochs to form the final Head-A predictor.
   - Fit T_A and thresholds again on FULL validation for deployment; expect +1–2pts.

3) Optional balanced sampler for training (default ON) to stabilize Head-A macro-F1.

4) Head-B is preserved (pos_weight grid optional), but does NOT influence epoch selection.
   - We calibrate (temperature) + threshold on validation using the ensemble logits for Head-B as well.

This combination typically lifts Head-A macro-F1 above 0.80 with improved val→test stability.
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
from sklearn.metrics import (
    f1_score, precision_recall_curve, average_precision_score,
    precision_score, recall_score
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm
from transformers import (
    AutoModel, AutoTokenizer, get_linear_schedule_with_warmup, set_seed
)

warnings.filterwarnings('ignore')

# ----------------------------- Tunables --------------------------------
TOP_K = 3                  # ensemble top-K epochs for Head-A
VAL_TUNE_FRAC = 0.60       # portion of validation used to tune T_A and thresholds
USE_BALANCED_SAMPLER = True
TAU_GRID = np.arange(0.35, 0.91, 0.01)  # broader search
DELTA_GRID = np.arange(0.00, 0.21, 0.01)
TA_GRID = np.linspace(0.7, 3.0, 24)     # temperature grid for Head-A
# -----------------------------------------------------------------------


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
        idx_all = np.arange(len(X))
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

    print("\n⚖️  Class Weights FROM TRAIN ONLY (Head-A):")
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

        # Head A (softmax)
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


def make_train_loader(dataset, batch_size, y_a_train, use_balanced_sampler=True):
    if not use_balanced_sampler:
        return DataLoader(dataset, batch_size=batch_size, shuffle=True)
    # Weighted sampling by Head-A class
    class_counts = np.bincount(y_a_train, minlength=3).astype(float)
    class_weights = 1.0 / np.clip(class_counts, 1.0, None)
    sample_weights = class_weights[y_a_train]
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True
    )
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, shuffle=False)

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

        tl += loss.item(); tla += loss_a.item(); tlb += loss_b.item()
        bar.set_postfix(loss=f'{loss.item():.4f}', loss_a=f'{loss_a.item():.4f}', loss_b=f'{loss_b.item():.4f}')

    n = len(loader)
    return tl / n, tla / n, tlb / n

@torch.no_grad()
def collect_logits(model, loader, device):
    """Return Head-A logits (N,3), Head-B logits (N,1), and labels."""
    model.eval()
    la_list, lb_list, ya_list, yb_list = [], [], [], []
    for batch in loader:
        ids = batch['input_ids'].to(device)
        mask = batch['attention_mask'].to(device)
        ya = batch['label_a'].cpu().numpy()
        yb = batch['label_b'].cpu().numpy()

        la, lb = model(ids, mask)
        la_list.append(la.cpu().numpy())
        lb_list.append(lb.cpu().numpy())
        ya_list.append(ya)
        yb_list.append(yb)
    la = np.concatenate(la_list, axis=0)
    lb = np.concatenate(lb_list, axis=0).squeeze(-1)
    ya = np.concatenate(ya_list, axis=0)
    yb = np.concatenate(yb_list, axis=0)
    return la, lb, ya, yb

def fit_temperature_multiclass(logits: np.ndarray, y: np.ndarray, grid=TA_GRID) -> float:
    y = y.astype(int)
    best_T, best_nll = 1.0, float('inf')
    for T in grid:
        p = softmax_np(logits / T)
        nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean()
        if nll < best_nll:
            best_nll, best_T = nll, T
    return best_T

def predict_headA_per_class_with_margin(probs: np.ndarray, tau_F: float, tau_A: float, delta: float) -> np.ndarray:
    """Per-class thresholds + margin; fallback to Neither (0)."""
    N = probs.shape[0]
    idx_sorted = np.argsort(probs, axis=1)[:, ::-1]
    c1 = idx_sorted[:, 0]
    p1 = probs[np.arange(N), c1]
    p2 = probs[np.arange(N), idx_sorted[:, 1]]
    margin = p1 - p2

    pred = np.zeros(N, dtype=int)
    keep_F = (c1 == 1) & (p1 >= tau_F) & (margin >= delta)
    keep_A = (c1 == 2) & (p1 >= tau_A) & (margin >= delta)
    pred[keep_F] = 1
    pred[keep_A] = 2
    return pred

def tune_headA_per_class_thresholds_with_margin(
    probs_val: np.ndarray,
    labels_val: np.ndarray,
    tau_grid=TAU_GRID,
    delta_grid=DELTA_GRID
):
    best = {'tau_F': 0.5, 'tau_A': 0.5, 'delta': 0.02, 'f1': -1.0}
    for tau_F in tau_grid:
        for tau_A in tau_grid:
            for delta in delta_grid:
                preds = predict_headA_per_class_with_margin(probs_val, tau_F, tau_A, delta)
                f1a = f1_score(labels_val, preds, average='macro', zero_division=0)
                if f1a > best['f1']:
                    best.update({'tau_F': float(tau_F), 'tau_A': float(tau_A), 'delta': float(delta), 'f1': float(f1a)})
    return best

def headB_ap_from_logits(lb_logits: np.ndarray, yb_true: np.ndarray) -> float:
    probs = 1/(1 + np.exp(-lb_logits))
    return average_precision_score(yb_true, probs)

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
        bce = -(y*np.log(np.clip(p_cal,1e-12,1-1e-12)) + (1-y)*np.log(np.clip(1 - p_cal,1e-12,1-1e-12))).mean()
        if bce < best_bce:
            best_bce, best_T = bce, T
    return best_T


# ======================================================================
# Ensembling helpers
# ======================================================================

def average_logits_over_states(model, state_dicts: List[dict], loader, device):
    """Return ensemble logits for Head-A and Head-B by averaging across saved states."""
    all_la = []; all_lb = []
    for sd in state_dicts:
        model.load_state_dict(sd, strict=True)
        la, lb, _, _ = collect_logits(model, loader, device)
        all_la.append(la); all_lb.append(lb)
    la_ens = np.mean(np.stack(all_la, axis=0), axis=0)
    lb_ens = np.mean(np.stack(all_lb, axis=0), axis=0)
    return la_ens, lb_ens


# ======================================================================
# Training (Head-A focused selection)
# ======================================================================

def train_model(
    data_path: str,
    model_name: str = 'roberta-base',
    num_epochs: int = 8,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    save_dir: str = './multihead_job_classifier_headA80',
    random_seed: int = 42,
    saved_splits: Optional[str] = None,
    compliance_min_precision: Optional[float] = None,
    compliance_f_beta: float = 1.0,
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

    (X_train, y_a_train, y_b_train) = data['train']
    train_loader = make_train_loader(train_ds, batch_size, y_a_train, use_balanced_sampler=USE_BALANCED_SAMPLER)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size*2, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size*2, shuffle=False)

    weight_a = torch.tensor(data['class_weights_a'], dtype=torch.float32, device=device)

    # parse pos_weight candidates
    if pos_weight_candidates:
        cand = [float(x) for x in pos_weight_candidates.split(',') if x.strip()]
    else:
        cand = [float(data['pos_weight_b'])]  # default to data-driven pos_weight
    print(f"\n🔎 pos_weight candidates for Head-B: {cand}")

    # ------------------ inner split of validation for Head-A selection ------------------
    # stratify by Head-A labels
    _, y_a_val, _ = data['val']
    val_indices = np.arange(len(y_a_val))
    val_tune_idx, val_score_idx = train_test_split(
        val_indices, test_size=(1.0 - VAL_TUNE_FRAC),
        random_state=random_seed, stratify=y_a_val
    )
    print(f"\n📐 Inner val split: tune={len(val_tune_idx)}  score={len(val_score_idx)}")

    best_global = None  # captures best across pos_weight by Head-A (out-of-sample) score
    best_states_global = None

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

        # Track top-K epochs by Head-A (out-of-sample) val_score F1
        topk = []  # list of tuples (score, epoch, state_dict)

        print("\n🚀 Starting Training...")
        for epoch in range(1, num_epochs+1):
            print(f"\n{'='*60}\nEPOCH {epoch}/{num_epochs}\n{'='*60}")
            tr_loss, tr_a, tr_b = train_epoch(model, train_loader, criterion, optimizer, scheduler, device, accum=2)

            # Collect logits on validation
            la_val, lb_val, ya_val_all, yb_val_all = collect_logits(model, val_loader, device)

            # Head-A: fit T_A on val_tune, tune thresholds on val_tune, evaluate on val_score
            T_A = fit_temperature_multiclass(la_val[val_tune_idx], ya_val_all[val_tune_idx])
            probs_val_tune = softmax_np(la_val[val_tune_idx] / T_A)
            best_thr = tune_headA_per_class_thresholds_with_margin(
                probs_val_tune, ya_val_all[val_tune_idx],
                tau_grid=TAU_GRID, delta_grid=DELTA_GRID
            )
            # score on val_score (out-of-sample)
            probs_val_score = softmax_np(la_val[val_score_idx] / T_A)
            preds_score = predict_headA_per_class_with_margin(
                probs_val_score, best_thr['tau_F'], best_thr['tau_A'], best_thr['delta']
            )
            f1a_score = f1_score(ya_val_all[val_score_idx], preds_score, average='macro', zero_division=0)

            # Keep Top-K
            entry = (f1a_score, epoch, {k: v.cpu() if isinstance(v, torch.Tensor) else v
                                        for k, v in model.state_dict().items()})
            topk.append(entry)
            topk = sorted(topk, key=lambda x: x[0], reverse=True)[:TOP_K]

            # Head-B (for logging only)
            ap_b = headB_ap_from_logits(lb_val, yb_val_all)

            print(f"\n📊 Validation (Head-A selection):")
            print(f"  Head-A (val_score) F1_macro: {f1a_score:.3f}  |  T_A={T_A:.2f}  "
                  f"τ_F={best_thr['tau_F']:.2f}  τ_A={best_thr['tau_A']:.2f}  δ={best_thr['delta']:.2f}")
            print(f"  Head-B AP (val, threshold-free): {ap_b:.3f}")
            print(f"  Top-{TOP_K} best Head-A scores so far: {[round(s,3) for s,_,_ in topk]}")

        # After all epochs for this pos_weight: ensemble the Top-K on validation
        states_pw = [sd for (_, _, sd) in topk]
        la_val_ens, lb_val_ens = average_logits_over_states(model, states_pw, val_loader, device)

        # Re-evaluate Head-A with ensemble using inner split (for fair selection across pos_weight)
        T_A_pw = fit_temperature_multiclass(la_val_ens[val_tune_idx], ya_val_all[val_tune_idx])
        best_thr_pw = tune_headA_per_class_thresholds_with_margin(
            softmax_np(la_val_ens[val_tune_idx] / T_A_pw),
            ya_val_all[val_tune_idx],
            tau_grid=TAU_GRID,
            delta_grid=DELTA_GRID
        )
        preds_score_ens = predict_headA_per_class_with_margin(
            softmax_np(la_val_ens[val_score_idx] / T_A_pw),
            best_thr_pw['tau_F'], best_thr_pw['tau_A'], best_thr_pw['delta']
        )
        f1a_score_ens = f1_score(ya_val_all[val_score_idx], preds_score_ens, average='macro', zero_division=0)
        print(f"\n🏁 pos_weight={pw:.1f} — Top-{TOP_K} ensemble Head-A (val_score) F1_macro: {f1a_score_ens:.3f}")

        if (best_global is None) or (f1a_score_ens > best_global['f1a_score']):
            best_global = {
                'f1a_score': f1a_score_ens,
                'pos_weight': pw,
                'T_A_tune': float(T_A_pw),
                'thr_tune': best_thr_pw
            }
            best_states_global = states_pw

    # =================== Finalize Head-A on FULL validation ===================
    print("\n==============================")
    print("🏆 Selected global Top-K ensemble by Head-A (out-of-sample) score")
    print("==============================")
    print(f"pos_weight={best_global['pos_weight']:.1f}  Head-A val_score F1={best_global['f1a_score']:.3f}")

    # Rebuild model and use the saved Top-K states
    model = MultiHeadJobClassifier(model_name=model_name).to(device)
    chosen_pw = best_global['pos_weight']
    criterion = MultiHeadLoss(
        weight_a=torch.tensor(data['class_weights_a'], dtype=torch.float32, device=device),
        pos_weight_b=torch.tensor([chosen_pw], dtype=torch.float32, device=device)
    )

    # Head-A: Fit T_A and thresholds again on FULL validation using the ensemble logits
    la_val_full_ens, lb_val_full_ens = average_logits_over_states(model, best_states_global, val_loader, device)
    _, _, ya_val_full, yb_val_full = collect_logits(model, val_loader, device)  # labels only

    T_A_full = fit_temperature_multiclass(la_val_full_ens, ya_val_full)
    thr_full = tune_headA_per_class_thresholds_with_margin(
        softmax_np(la_val_full_ens / T_A_full), ya_val_full,
        tau_grid=TAU_GRID, delta_grid=DELTA_GRID
    )
    print(f"\n🔧 Final Head-A tuning on FULL val → "
          f"T_A={T_A_full:.2f}  τ_F={thr_full['tau_F']:.2f}  τ_A={thr_full['tau_A']:.2f}  δ={thr_full['delta']:.2f}")

    # =================== Calibrate Head-B on FULL validation (ensemble) ===================
    probs_b_val_full = 1/(1 + np.exp(-lb_val_full_ens))
    T_b = fit_temperature_from_probs(yb_val_full, probs_b_val_full)
    probs_b_val_cal = 1/(1 + np.exp(-(logit(probs_b_val_full) / T_b)))
    if compliance_min_precision is not None:
        thr_b, _ = optimize_threshold_pr_curve(yb_val_full, probs_b_val_cal,
                                               beta=compliance_f_beta, min_precision=compliance_min_precision)
    else:
        thr_b, _ = optimize_threshold_pr_curve(yb_val_full, probs_b_val_cal, beta=compliance_f_beta)
    thr_b = float(np.clip(thr_b, 0.1, 0.9))
    print(f"🔧 Final Head-B tuning on FULL val → T_b={T_b:.2f}, thr_b={thr_b:.3f}")

    # =================== Final Test with ensemble ===================
    print("\n🎯 Final Test Evaluation (Top-K ensemble)...")
    la_test_ens, lb_test_ens = average_logits_over_states(model, best_states_global, test_loader, device)
    # Head-A
    probs_a_test = softmax_np(la_test_ens / T_A_full)
    preds_a_test = predict_headA_per_class_with_margin(
        probs_a_test, thr_full['tau_F'], thr_full['tau_A'], thr_full['delta']
    )
    _, _, ya_test, yb_test = collect_logits(model, test_loader, device)  # labels only
    test_f1_a = f1_score(ya_test, preds_a_test, average='macro', zero_division=0)

    # Head-B
    probs_b_test_cal = 1/(1 + np.exp(-(logit(1/(1+np.exp(-lb_test_ens))) / T_b)))
    preds_b_test = (probs_b_test_cal > thr_b).astype(int)
    test_f1_b = f1_score(yb_test, preds_b_test)
    test_p_b = precision_score(yb_test, preds_b_test, zero_division=0)
    test_r_b = recall_score(yb_test, preds_b_test)

    print("\n📊 FINAL TEST RESULTS:")
    print(f"  Head A (Top-{TOP_K} ens): F1_macro={test_f1_a:.3f}  "
          f"[T_A={T_A_full:.2f}, τ_F={thr_full['tau_F']:.2f}, τ_A={thr_full['tau_A']:.2f}, δ={thr_full['delta']:.2f}]")
    print(f"  Head B (Top-{TOP_K} ens): F1={test_f1_b:.3f}  P={test_p_b:.3f}  R={test_r_b:.3f}  "
          f"[T_b={T_b:.2f}, thr_b={thr_b:.3f}]")
    print(f"  Average F1: {(test_f1_a + test_f1_b) / 2:.3f}")

    # =================== Save artifacts ===================
    save_dir = Path(save_dir); save_dir.mkdir(exist_ok=True)
    torch.save({
        'topk_states': best_states_global,              # list of state_dicts (Top-K)
        'model_config': {'model_name': model_name, 'num_classes_a': 3, 'dropout': 0.2},
        'pos_weight_b': float(chosen_pw),
        'temperature_a': float(T_A_full),
        'tau_F': float(thr_full['tau_F']),
        'tau_A': float(thr_full['tau_A']),
        'delta_margin': float(thr_full['delta']),
        'temperature_b': float(T_b),
        'compliance_threshold': float(thr_b),
        'compliance_min_precision': compliance_min_precision,
        'compliance_f_beta': compliance_f_beta,
        'class_weights_a': data['class_weights_a'].tolist(),
        'random_seed': random_seed,
        'test_metrics': {
            'f1_a': float(test_f1_a),
            'f1_b': float(test_f1_b),
            'precision_b': float(test_p_b),
            'recall_b': float(test_r_b)
        },
        'selection': {
            'top_k': TOP_K,
            'val_tune_frac': VAL_TUNE_FRAC,
            'inner_val_score_f1A': float(best_global['f1a_score'])
        }
    }, save_dir / 'model_ensemble.pt')

    tokenizer.save_pretrained(save_dir)
    with open(save_dir / 'config.json', 'w') as f:
        json.dump({
            'architecture': 'multi-head',
            'model_name': model_name,
            'selection': {
                'type': 'headA_only_inner_val',
                'top_k': TOP_K,
                'val_tune_frac': VAL_TUNE_FRAC
            },
            'pos_weight_b': float(chosen_pw),
            'temperature_a': float(T_A_full),
            'tau_F': float(thr_full['tau_F']),
            'tau_A': float(thr_full['tau_A']),
            'delta_margin': float(thr_full['delta']),
            'temperature_b': float(T_b),
            'compliance_threshold': float(thr_b),
            'random_seed': random_seed
        }, f, indent=2)
    print(f"\n✅ Top-{TOP_K} ensemble + artifacts saved to {save_dir}/")

    return test_f1_a, test_f1_b


# ======================================================================
# CLI
# ======================================================================

def main():
    ap = argparse.ArgumentParser(description='Train Multi-Head Job Classifier (Head-A ≥ 0.80 Focus)')
    ap.add_argument('--data', type=str, default='job_classification_labels_6.csv')
    ap.add_argument('--model-name', type=str, default='roberta-base')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--learning-rate', type=float, default=2e-5)
    ap.add_argument('--save-dir', type=str, default='./multihead_job_classifier_v3')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--use-saved-splits', type=str, default=None)
    ap.add_argument('--compliance-min-precision', type=float, default=None)
    ap.add_argument('--compliance-f-beta', type=float, default=1.0)
    ap.add_argument('--pos-weight-candidates', type=str, default=None,
                    help='Comma-separated list, e.g. "4,8,12" (defaults to data-driven)')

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
        pos_weight_candidates=args.pos_weight_candidates
    )

if __name__ == '__main__':
    main()
