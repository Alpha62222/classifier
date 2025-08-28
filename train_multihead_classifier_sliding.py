#!/usr/bin/env python3
"""
Multi-Head Job Classification Training Script - FIXED VERSION + SLIDING WINDOW

Fixes preserved:
1) Weight leakage - compute weights from TRAIN only
2) RoBERTa pooling - explicit CLS token
3) Compliance thresholding - PR curve w/ optional min precision
4) Locked splits via saved indices

Adds (large contexts):
- Sliding-window tokenization for long texts using HF overflow windows.
- TRAIN: one random window per doc per epoch (keeps doc weights equal).
- EVAL/CALIBRATION/TEST: aggregate logits across ALL windows per doc (mean of logits),
  then compute metrics, tune tau, fit temperatures, and set thresholds.

CLI adds:
--max-length (window size), --stride (overlap), --eval-batch-size
"""

import argparse
import json
import os
import random
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    precision_recall_curve, average_precision_score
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


# ============================================================================ #
# Utilities
# ============================================================================ #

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
    p = np.clip(p, 1e-12, 1-1e-12)
    return np.log(p/(1-p))


# ============================================================================ #
# Data / Labels
# ============================================================================ #

def prepare_multihead_labels(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert original labels to multi-head format:
    - Head A: {0: Neither, 1: Foundation, 2: Applied}
    - Head B: Compliance (binary)
    """
    labels_a, labels_b = [], []
    for idx, row in df.iterrows():
        if row['foundation'] == 1 and row['applied'] == 1:
            labels_a.append(1)  # tie → Foundation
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
        strat_all = y_a * 2 + y_b  # preserves interplay between heads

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


# ============================================================================ #
# Dataset (TRAIN = random window per doc; EVAL handled separately)
# ============================================================================ #

class MultiHeadJobDataset(Dataset):
    """
    TRAINING dataset:
      - For each text, precomputes (or lazily caches) overlapping windows using tokenizer
        with return_overflowing_tokens=True.
      - __getitem__ returns ONE RANDOM window for that doc each epoch.
    EVAL/TEST is done via dedicated sliding-window functions below (uses ALL windows).
    """
    def __init__(self, texts, labels_a, labels_b, tokenizer, max_length=512, stride=128):
        self.texts = texts
        self.labels_a = labels_a
        self.labels_b = labels_b
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride
        self._cache = {}  # idx -> {'input_ids': Tensor[K,L], 'attention_mask': Tensor[K,L]}
        self._rng = np.random.default_rng(1234)

    def set_epoch(self, epoch: int):
        # change randomness across epochs
        self._rng = np.random.default_rng(1234 + epoch)

    def __len__(self): return len(self.texts)

    def _get_windows(self, idx: int):
        if idx in self._cache:
            return self._cache[idx]
        text = str(self.texts[idx])
        enc = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            stride=self.stride,
            return_overflowing_tokens=True,
            return_tensors='pt'
        )
        pack = {'input_ids': enc['input_ids'], 'attention_mask': enc['attention_mask']}
        self._cache[idx] = pack
        return pack

    def __getitem__(self, idx):
        pack = self._get_windows(idx)
        K = pack['input_ids'].size(0)
        k = int(self._rng.integers(low=0, high=K))  # random window for this doc
        return {
            'input_ids': pack['input_ids'][k],
            'attention_mask': pack['attention_mask'][k],
            'label_a': torch.tensor(self.labels_a[idx], dtype=torch.long),
            'label_b': torch.tensor(self.labels_b[idx], dtype=torch.float)
        }


# ============================================================================ #
# Model
# ============================================================================ #

class MultiHeadJobClassifier(nn.Module):
    def __init__(self, model_name='roberta-base', num_classes_a=3, dropout=0.2):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size

        self.dropout_shared = nn.Dropout(dropout)

        # Head A: (0 Neither, 1 Foundation, 2 Applied)
        self.head_a = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size // 2, num_classes_a)
        )

        # Head B: Compliance (binary)
        self.head_b = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for head in [self.head_a, self.head_b]:
            for m in head.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        m.bias.data.zero_()

    def forward(self, input_ids, attention_mask=None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        cls = self.dropout_shared(cls)
        logits_a = self.head_a(cls)          # (B,3)
        logits_b = self.head_b(cls)          # (B,1)
        return logits_a, logits_b


# ============================================================================ #
# Loss
# ============================================================================ #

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


# ============================================================================ #
# Sliding-window evaluation helpers (aggregate logits across all windows)
# ============================================================================ #

@torch.no_grad()
def _encode_overflow_windows(tokenizer, texts, max_length, stride):
    """
    Tokenize a *list* of texts into overlapping windows using HF overflow.
    Returns:
      input_ids, attention_mask (torch.LongTensor [N_chunks, L]),
      doc_map (np.array [N_chunks]) mapping each chunk -> doc index
      n_docs (int)
    """
    enc = tokenizer(
        list(map(str, texts)),
        truncation=True,
        padding='max_length',
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        return_tensors='pt'
    )
    doc_map = enc.pop('overflow_to_sample_mapping').cpu().numpy()
    return enc['input_ids'], enc['attention_mask'], doc_map, len(texts)

@torch.no_grad()
def forward_sliding_aggregate_logits(model, tokenizer, texts, batch_size, max_length, stride, device):
    """
    Runs the model over all windows for all texts and returns per-document
    aggregated logits (mean of window logits) for both heads.
    """
    input_ids, attention_mask, doc_map, n_docs = _encode_overflow_windows(
        tokenizer, texts, max_length, stride
    )
    # Run in batches
    logits_a_chunks = []
    logits_b_chunks = []
    for i in range(0, input_ids.size(0), batch_size):
        ids = input_ids[i:i+batch_size].to(device)
        mask = attention_mask[i:i+batch_size].to(device)
        la, lb = model(ids, mask)
        logits_a_chunks.append(la.cpu())
        logits_b_chunks.append(lb.cpu())
    logits_a_all = torch.cat(logits_a_chunks, dim=0)   # (N_chunks, 3)
    logits_b_all = torch.cat(logits_b_chunks, dim=0)   # (N_chunks, 1)

    # Aggregate by mean of logits per doc
    la_sum = torch.zeros((n_docs, logits_a_all.size(1)))
    lb_sum = torch.zeros((n_docs, 1))
    counts = torch.zeros((n_docs, 1))
    for idx_chunk in range(logits_a_all.size(0)):
        d = int(doc_map[idx_chunk])
        la_sum[d] += logits_a_all[idx_chunk]
        lb_sum[d] += logits_b_all[idx_chunk]
        counts[d] += 1.0
    la_doc = la_sum / counts
    lb_doc = lb_sum / counts
    return la_doc, lb_doc  # torch tensors on CPU

def evaluate_sliding(
    model, tokenizer, texts, labels_a, labels_b, criterion,
    max_length, stride, eval_batch_size, device
):
    """
    Aggregate over all windows for each doc, then compute losses and metrics.
    Ensures criterion inputs are on the same device as its weights.
    """
    model.eval()

    # 1) Run sliding windows and get per-document aggregated logits (CPU)
    la_doc_cpu, lb_doc_cpu = forward_sliding_aggregate_logits(
        model, tokenizer, texts, eval_batch_size, max_length, stride, device
    )

    # 2) Build label tensors (CPU)
    ya_cpu = torch.tensor(labels_a, dtype=torch.long)
    yb_cpu = torch.tensor(labels_b, dtype=torch.float)

    # 3) Compute losses ON THE SAME DEVICE AS THE CRITERION WEIGHTS
    la_doc = la_doc_cpu.to(device)
    lb_doc = lb_doc_cpu.to(device)
    ya = ya_cpu.to(device)
    yb = yb_cpu.to(device)
    loss, loss_a, loss_b = criterion(la_doc, lb_doc, ya, yb)

    # 4) Metrics on CPU
    preds_a = la_doc_cpu.argmax(dim=1).numpy()
    f1_a_macro = f1_score(labels_a, preds_a, average='macro', zero_division=0)

    probs_b = torch.sigmoid(lb_doc_cpu).squeeze(-1).numpy()
    preds_b = (probs_b > 0.5).astype(int)
    f1_b = f1_score(labels_b, preds_b, zero_division=0)

    metrics = {
        'loss': float(loss.item()),
        'loss_a': float(loss_a.item()),
        'loss_b': float(loss_b.item()),
        'f1_a_macro': float(f1_a_macro),
        'f1_b': float(f1_b)
    }
    return metrics, preds_a, probs_b


@torch.no_grad()
def collect_headA_probs_sliding(
    model, tokenizer, texts, labels_a, max_length, stride, eval_batch_size, device
):
    la_doc, _ = forward_sliding_aggregate_logits(
        model, tokenizer, texts, eval_batch_size, max_length, stride, device
    )
    probs = torch.softmax(la_doc, dim=1).numpy()
    return probs, np.array(labels_a)


def headB_ap_sliding(
    model, tokenizer, texts, labels_b, max_length, stride, eval_batch_size, device
):
    _, lb_doc = forward_sliding_aggregate_logits(
        model, tokenizer, texts, eval_batch_size, max_length, stride, device
    )
    probs_b = torch.sigmoid(lb_doc).squeeze(-1).numpy()
    return average_precision_score(np.array(labels_b), probs_b), probs_b


# ============================================================================ #
# Tau tuning (Head-A) + PR thresholding (Head-B)
# ============================================================================ #

def tune_tau_headA_from_probs(probs_a, labels_a, tau_grid=np.arange(0.50, 0.71, 0.01)):
    pmax = probs_a.max(axis=1)
    imax = probs_a.argmax(axis=1)
    best_tau, best_f1 = float(tau_grid[0]), -1.0
    for tau in tau_grid:
        preds = np.where(pmax >= tau, imax, 0)
        f1a = f1_score(labels_a, preds, average='macro', zero_division=0)
        if f1a > best_f1:
            best_f1, best_tau = f1a, float(tau)
    return best_tau, best_f1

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
            return thresholds[j], float(f.max())
    f = (1 + beta**2) * precisions * recalls / np.clip(beta**2 * precisions + recalls, 1e-12, None)
    f = np.nan_to_num(f, nan=0.0)
    j = int(np.argmax(f))
    return thresholds[j], float(f[j])

def fit_temperature_from_probs(y_true, probs, grid=np.linspace(0.5, 3.0, 26)):
    z = logit(np.asarray(probs)); y = np.asarray(y_true).astype(float)
    best_T, best_bce = 1.0, float('inf')
    for T in grid:
        p_cal = 1/(1 + np.exp(-(z / T)))
        bce = -(y*np.log(p_cal + 1e-12) + (1-y)*np.log(1 - p_cal + 1e-12)).mean()
        if bce < best_bce:
            best_bce, best_T = bce, T
    return best_T


# ============================================================================ #
# Train / Eval loops
# ============================================================================ #

def train_epoch(model, loader, crit, opt, sch, device, accum=1, epoch_idx=0, train_ds=None):
    if train_ds is not None:
        train_ds.set_epoch(epoch_idx)
    model.train()
    tl = tla = tlb = 0.0
    bar = tqdm(loader, desc=f'Training (epoch {epoch_idx+1})')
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


# ============================================================================ #
# Training Pipeline (with sliding window eval)
# ============================================================================ #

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
    max_length: int = 512,            # window size
    stride: int = 128,                # token overlap
    eval_batch_size: int = 16         # chunk inference batch size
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

    train_ds = MultiHeadJobDataset(*data['train'], tokenizer, max_length=max_length, stride=stride)
    val_texts, val_y_a, val_y_b = data['val']
    test_texts, test_y_a, test_y_b = data['test']

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    weight_a = torch.tensor(data['class_weights_a'], dtype=torch.float32, device=device)

    # -------- pos_weight grid search by validation AP (threshold-free) ----------
    candidate_pos_weights = [4.0]
    best_bundle = None

    for pw in candidate_pos_weights:
        print(f"\n🔎 Trying Head-B pos_weight={pw:.1f}")
        model = MultiHeadJobClassifier(model_name=model_name).to(device)
        pos_weight_b = torch.tensor([pw], dtype=torch.float32, device=device)
        criterion = MultiHeadLoss(weight_a=weight_a, pos_weight_b=pos_weight_b)

        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
        total_steps = len(train_loader) * num_epochs
        warmup_steps = int(0.1 * total_steps)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

        best_val_loss = float('inf')
        best_state = None
        history = {'train_loss': [], 'val_loss': [], 'val_f1_a': [], 'val_f1_b': []}

        print("\n🚀 Starting Training...")
        for epoch in range(num_epochs):
            print(f"\n{'='*60}")
            print(f"EPOCH {epoch+1}/{num_epochs}")
            print('='*60)

            tr_loss, tr_a, tr_b = train_epoch(
                model, train_loader, criterion, optimizer, scheduler, device,
                accum=2, epoch_idx=epoch, train_ds=train_ds
            )

            # Sliding-window VAL
            val_metrics, _, _ = evaluate_sliding(
                model, tokenizer, val_texts, val_y_a, val_y_b, criterion,
                max_length, stride, eval_batch_size, device
            )

            history['train_loss'].append(tr_loss)
            history['val_loss'].append(val_metrics['loss'])
            history['val_f1_a'].append(val_metrics['f1_a_macro'])
            history['val_f1_b'].append(val_metrics['f1_b'])

            print(f"\n📊 Results:")
            print(f"  Train Loss: {tr_loss:.4f}")
            print(f"  Val Loss:   {val_metrics['loss']:.4f}")
            print(f"  Val F1 (Head A): {val_metrics['f1_a_macro']:.3f}")
            print(f"  Val F1 (Head B): {val_metrics['f1_b']:.3f}")

            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                best_state = model.state_dict().copy()
                print("✅ New best (by val loss) for this pos_weight")

        # restore best by val loss for this pos_weight
        model.load_state_dict(best_state)

        # compute validation AP for Head-B (threshold-free), on aggregated windows
        ap_b, _ = headB_ap_sliding(
            model, tokenizer, val_texts, val_y_b, max_length, stride, eval_batch_size, device
        )
        print(f"  Validation AP (Head B) with pos_weight={pw:.1f}: {ap_b:.3f}")

        if (best_bundle is None) or (ap_b > best_bundle['ap_b']):
            best_bundle = {
                'model_state': model.state_dict().copy(),
                'history': history,
                'ap_b': ap_b,
                'pos_weight': pw
            }

    # load the best pos_weight model
    chosen_pw = best_bundle['pos_weight']
    print(f"\n🏆 Selected pos_weight for Head-B by validation AP: {chosen_pw:.1f} (AP={best_bundle['ap_b']:.3f})")
    model = MultiHeadJobClassifier(model_name=model_name).to(device)
    model.load_state_dict(best_bundle['model_state'])
    pos_weight_b = torch.tensor([chosen_pw], dtype=torch.float32, device=device)
    criterion = MultiHeadLoss(weight_a=weight_a, pos_weight_b=pos_weight_b)
    history = best_bundle['history']

    # --------- Head-A: tune tau on sliding-window aggregated probs ----------
    print("\n🔧 Tuning Head-A confidence guard (tau) on validation (sliding windows)...")
    val_probs_a, val_labels_a = collect_headA_probs_sliding(
        model, tokenizer, val_texts, val_y_a, max_length, stride, eval_batch_size, device
    )
    best_tau, best_f1a = tune_tau_headA_from_probs(val_probs_a, val_labels_a)
    print(f"✅ Best tau={best_tau:.2f} → Val Head-A macro-F1={best_f1a:.3f}")

    # --------- Head-B temperature scaling on validation (sliding windows) ----------
    print("\n🌡️  Fitting Head-B temperature on validation (sliding windows)...")
    _, val_probs_b_raw = headB_ap_sliding(
        model, tokenizer, val_texts, val_y_b, max_length, stride, eval_batch_size, device
    )
    T_b = fit_temperature_from_probs(val_y_b, val_probs_b_raw)
    print(f"✅ Temperature T_b={T_b:.2f}")
    val_probs_b_cal = 1/(1 + np.exp(-(logit(np.array(val_probs_b_raw)) / T_b)))

    # --------- Optimize compliance threshold on calibrated validation ----------
    print("\n🔍 Optimizing Compliance Threshold with PR Curve (calibrated)...")
    if compliance_min_precision is not None:
        print(f"  Using minimum precision constraint: {compliance_min_precision:.2f}")
        best_thr_b, best_score = optimize_threshold_pr_curve(
            np.array(val_y_b), val_probs_b_cal,
            beta=compliance_f_beta, min_precision=compliance_min_precision
        )
    else:
        print(f"  Optimizing F-{compliance_f_beta:.1f} score")
        best_thr_b, best_score = optimize_threshold_pr_curve(
            np.array(val_y_b), val_probs_b_cal, beta=compliance_f_beta
        )
    best_thr_b = float(np.clip(best_thr_b, 0.1, 0.9))
    val_preds_b = (val_probs_b_cal > best_thr_b).astype(int)
    val_p_b = precision_score(val_y_b, val_preds_b, zero_division=0)
    val_r_b = recall_score(val_y_b, val_preds_b)
    val_f1_b = f1_score(val_y_b, val_preds_b)
    print(f"✅ Optimal threshold: {best_thr_b:.3f} (Score: {best_score:.3f})")
    print(f"  Validation (calibrated) @thr={best_thr_b:.3f} → P={val_p_b:.3f} R={val_r_b:.3f} F1={val_f1_b:.3f}")

    # --------- Final Test (sliding windows) ----------
    print("\n🎯 Final Test Evaluation (sliding windows)...")
    # Head-A with tau
    la_test, lb_test = forward_sliding_aggregate_logits(
        model, tokenizer, test_texts, eval_batch_size, max_length, stride, device
    )
    probs_a_test = torch.softmax(la_test, dim=1).numpy()
    pmax_t, imax_t = probs_a_test.max(axis=1), probs_a_test.argmax(axis=1)
    preds_a_tau = np.where(pmax_t >= best_tau, imax_t, 0)
    test_f1_a = f1_score(test_y_a, preds_a_tau, average='macro', zero_division=0)

    # Head-B with T + thr
    probs_b_test_raw = torch.sigmoid(lb_test).squeeze(-1).numpy()
    probs_b_test_cal = 1/(1 + np.exp(-(logit(np.array(probs_b_test_raw)) / T_b)))
    test_preds_b = (probs_b_test_cal > best_thr_b).astype(int)
    test_f1_b = f1_score(test_y_b, test_preds_b)
    test_p_b = precision_score(test_y_b, test_preds_b, zero_division=0)
    test_r_b = recall_score(test_y_b, test_preds_b)

    print("\n📊 FINAL TEST RESULTS:")
    print(f"  Head A F1 (macro, tau={best_tau:.2f}): {test_f1_a:.3f}")
    print(f"  Head B (T={T_b:.2f}, thr={best_thr_b:.3f}): F1={test_f1_b:.3f}  P={test_p_b:.3f}  R={test_r_b:.3f}")
    print(f"  Average F1: {(test_f1_a + test_f1_b) / 2:.3f}")

    # Save artifacts
    save_dir = Path(save_dir); save_dir.mkdir(exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {'model_name': model_name, 'num_classes_a': 3, 'dropout': 0.2},
        'pos_weight_b': chosen_pw,
        'temperature_b': float(T_b),
        'tau_head_a': float(best_tau),
        'compliance_threshold': best_thr_b,
        'compliance_min_precision': compliance_min_precision,
        'compliance_f_beta': compliance_f_beta,
        'class_weights_a': data['class_weights_a'].tolist(),
        'history': history,
        'random_seed': random_seed,
        'sliding_window': {'max_length': max_length, 'stride': stride, 'eval_batch_size': eval_batch_size},
        'val_metrics': {'precision_b': val_p_b, 'recall_b': val_r_b, 'f1_b': val_f1_b},
        'test_metrics': {'f1_a': float(test_f1_a), 'f1_b': float(test_f1_b),
                         'precision_b': float(test_p_b), 'recall_b': float(test_r_b)}
    }, save_dir / 'model.pt')

    tokenizer.save_pretrained(save_dir)
    with open(save_dir / 'config.json', 'w') as f:
        json.dump({
            'architecture': 'multi-head',
            'model_name': model_name,
            'pos_weight_b': chosen_pw,
            'temperature_b': float(T_b),
            'tau_head_a': float(best_tau),
            'compliance_threshold': best_thr_b,
            'compliance_optimization': {'method': 'pr_curve_calibrated',
                                        'min_precision': compliance_min_precision,
                                        'f_beta': compliance_f_beta},
            'sliding_window': {'max_length': max_length, 'stride': stride, 'eval_batch_size': eval_batch_size},
            'random_seed': random_seed
        }, f, indent=2)
    print(f"\n✅ Model saved to {save_dir}/")
    return model, tokenizer, best_thr_b


# ============================================================================ #
# Main
# ============================================================================ #

def main():
    parser = argparse.ArgumentParser(description='Train Multi-Head Job Classifier (Fixed + Sliding Window)')
    parser.add_argument('--data', type=str, default='job_classification_labels_6.csv')
    parser.add_argument('--model-name', type=str, default='roberta-base')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--save-dir', type=str, default='./multihead_job_classifier_fixed')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--use-saved-splits', type=str, default=None)
    parser.add_argument('--compliance-min-precision', type=float, default=None)
    parser.add_argument('--compliance-f-beta', type=float, default=1.0)
    # Sliding-window args
    parser.add_argument('--max-length', type=int, default=512, help='Window size in tokens')
    parser.add_argument('--stride', type=int, default=128, help='Token overlap between windows')
    parser.add_argument('--eval-batch-size', type=int, default=16, help='Batch size for chunked eval')
    args = parser.parse_args()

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
        max_length=args.max_length,
        stride=args.stride,
        eval_batch_size=args.eval_batch_size
    )

if __name__ == '__main__':
    main()
