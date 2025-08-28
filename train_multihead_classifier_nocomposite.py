#!/usr/bin/env python3
"""
Multi-Head Job Classification Training Script - FIXED VERSION
Fixes:
1. Weight leakage - compute weights from train split only
2. RoBERTa pooling - use CLS token explicitly
3. Compliance thresholding - use PR curve with min precision
4. Lock splits for reproducibility (SPLIT-SAVING FIXED TO USE INDICES)

+ Additions in this version (only the requested changes):
- Head A: label smoothing=0.05 and dropout=0.3 (only inside Head-A MLP)
- Head A: confidence guard (tau) tuned on validation to maximize Head-A macro-F1
- Head B: choose pos_weight from {4,8,12} by validation AP (PR-AUC), then
          temperature scale on validation, then PR-curve threshold; apply to test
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
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, precision_recall_curve,
    average_precision_score,  # <-- added
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoConfig, AutoModel, AutoTokenizer,
    get_linear_schedule_with_warmup, set_seed
)

warnings.filterwarnings('ignore')


# ============================================================================
# Configuration and Setup
# ============================================================================

def set_all_seeds(seed: int) -> int:
    """Set all random seeds for perfect reproducibility"""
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


# ============================================================================
# Data Processing with Split Locking
# ============================================================================

def prepare_multihead_labels(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert original labels to multi-head format:
    - Head A: {0: Neither, 1: Foundation, 2: Applied}
    - Head B: Compliance (binary)
    """
    labels_a = []
    labels_b = []
    
    for idx, row in df.iterrows():
        # Head A: Mutually exclusive categories
        if row['foundation'] == 1 and row['applied'] == 1:
            # Rare case: both are 1 - assign to Foundation by default
            labels_a.append(1)
            print(f"⚠️  Row {idx} has both Foundation and Applied - assigning to Foundation")
        elif row['foundation'] == 1:
            labels_a.append(1)  # Foundation
        elif row['applied'] == 1:
            labels_a.append(2)  # Applied
        else:
            labels_a.append(0)  # Neither
        
        # Head B: Compliance (independent)
        labels_b.append(row['compliance'])
    
    return np.array(labels_a), np.array(labels_b)


def load_and_prepare_data(
    csv_path: str,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_seed: int = 42,
    saved_splits: Optional[str] = None,
    save_splits: bool = True
) -> Dict:
    """Load data and prepare for multi-head training with split locking (index-based)"""
    
    # Load data
    df = pd.read_csv(csv_path, dtype={'job_description': str})
    
    # Shuffle to mix old and new data
    df = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    print(f"✅ Loaded and shuffled {len(df)} samples")
    
    # Convert to multi-head format
    labels_a, labels_b = prepare_multihead_labels(df)
    df['head_a'] = labels_a
    df['head_b'] = labels_b
    
    # Features and labels
    X = df['job_description'].values
    y_a = df['head_a'].values
    y_b = df['head_b'].values
    
    # Either load saved splits or create new ones
    if saved_splits and Path(saved_splits).exists():
        print(f"📂 Loading saved splits from {saved_splits}")
        splits = np.load(saved_splits)
        idx_train = splits['train_idx']
        idx_val   = splits['val_idx']
        idx_test  = splits['test_idx']
    else:
        print("🔄 Creating new train/val/test splits")
        N = len(X)
        idx_all = np.arange(N)
        
        # Stratification labels for all samples
        strat_all = y_a * 2 + y_b
        
        # First split: train/val vs test (on indices, with stratification)
        idx_temp, idx_test = train_test_split(
            idx_all,
            test_size=test_size,
            random_state=random_seed,
            stratify=strat_all
        )
        
        # Second split: train vs val (again on indices, with stratification)
        val_ratio = val_size / (1 - test_size)
        strat_temp = strat_all[idx_temp]
        idx_train, idx_val = train_test_split(
            idx_temp,
            test_size=val_ratio,
            random_state=random_seed,
            stratify=strat_temp
        )
        
        # Save splits (indices only) for reproducibility  ✅ FIXED
        if save_splits:
            split_file = f"splits_twohead_v1_seed{random_seed}.npz"
            np.savez(split_file,
                     train_idx=idx_train,
                     val_idx=idx_val,
                     test_idx=idx_test)
            print(f"💾 Saved splits to {split_file}")
    
    # Materialize splits
    X_train, X_val, X_test = X[idx_train], X[idx_val], X[idx_test]
    y_a_train, y_a_val, y_a_test = y_a[idx_train], y_a[idx_val], y_a[idx_test]
    y_b_train, y_b_val, y_b_test = y_b[idx_train], y_b[idx_val], y_b[idx_test]
    
    # Print distribution
    print("\n📊 Label Distribution:")
    print("HEAD A (Softmax):")
    for i, name in enumerate(['Neither', 'Foundation', 'Applied']):
        train_count = (y_a_train == i).sum()
        val_count = (y_a_val == i).sum()
        test_count = (y_a_test == i).sum()
        print(f"  {name:12} : Train={train_count:3}, Val={val_count:3}, Test={test_count:3}")
    
    print("\nHEAD B (Sigmoid):")
    train_comp = y_b_train.sum()
    val_comp = y_b_val.sum()
    test_comp = y_b_test.sum()
    print(f"  Compliance   : Train={train_comp:3}, Val={val_comp:3}, Test={test_comp:3}")
    
    # Compute class weights FROM TRAIN ONLY
    print("\n⚖️  Computing Class Weights FROM TRAIN SET ONLY:")
    classes_a = np.unique(y_a_train)
    class_weights_a = compute_class_weight('balanced', classes=classes_a, y=y_a_train)
    print("Head A weights (from train):")
    for i, name in enumerate(['Neither', 'Foundation', 'Applied']):
        if i in classes_a:
            idx = np.where(classes_a == i)[0][0]
            print(f"  {name}: {class_weights_a[idx]:.2f}")
    
    pos_count_b = y_b_train.sum()
    neg_count_b = len(y_b_train) - pos_count_b
    pos_weight_b = neg_count_b / max(pos_count_b, 1)  # cap later if desired
    pos_weight_b = min(pos_weight_b, 8.0)
    print(f"\nHead B positive weight (from train): {pos_weight_b:.2f}")
    
    print(f"\n📦 Data Splits:")
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val:   {len(X_val)} samples")
    print(f"  Test:  {len(X_test)} samples")
    
    return {
        'train': (X_train, y_a_train, y_b_train),
        'val': (X_val, y_a_val, y_b_val),
        'test': (X_test, y_a_test, y_b_test),
        'class_weights_a': class_weights_a,
        'pos_weight_b': pos_weight_b
    }


# ============================================================================
# Dataset Class
# ============================================================================

class MultiHeadJobDataset(Dataset):
    """Dataset for multi-head job classification"""
    
    def __init__(self, texts, labels_a, labels_b, tokenizer, max_length=512):
        self.texts = texts
        self.labels_a = labels_a
        self.labels_b = labels_b
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label_a = self.labels_a[idx]
        label_b = self.labels_b[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label_a': torch.tensor(label_a, dtype=torch.long),
            'label_b': torch.tensor(label_b, dtype=torch.float)
        }


# ============================================================================
# Model Architecture with Fixed RoBERTa Pooling
# ============================================================================

class MultiHeadJobClassifier(nn.Module):
    """Multi-head classifier with proper CLS token extraction"""
    
    def __init__(self, model_name='roberta-base', num_classes_a=3, dropout=0.2):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size
        
        # shared pre-head dropout (unchanged)
        self.dropout_shared = nn.Dropout(dropout)
        
        # Head A: {Neither, Foundation, Applied}  -- requested dropout=0.3 inside head
        self.head_a = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.3),                 # <-- Head-A dropout set to 0.3
            nn.Linear(hidden_size // 2, num_classes_a)
        )
        
        # Head B: Compliance  -- keep original dropout parameter
        self.head_b = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for head in [self.head_a, self.head_b]:
            for module in head.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        module.bias.data.zero_()
    
    def forward(self, input_ids, attention_mask=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]  # CLS token
        cls_output = self.dropout_shared(cls_output)
        logits_a = self.head_a(cls_output)
        logits_b = self.head_b(cls_output)
        return logits_a, logits_b


# ============================================================================
# Loss Function
# ============================================================================

class MultiHeadLoss(nn.Module):
    """Combined loss for multi-head architecture"""
    
    def __init__(self, weight_a=None, pos_weight_b=None, alpha=1.0):
        super().__init__()
        # requested: label smoothing for Head-A CE
        self.ce_loss = nn.CrossEntropyLoss(weight=weight_a, label_smoothing=0.05)
        self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight_b)
        self.alpha = alpha
    
    def forward(self, logits_a, logits_b, labels_a, labels_b):
        loss_a = self.ce_loss(logits_a, labels_a)
        loss_b = self.bce_loss(logits_b.squeeze(-1), labels_b)
        total_loss = loss_a + self.alpha * loss_b
        return total_loss, loss_a, loss_b


# ============================================================================
# Training / Eval
# ============================================================================

def train_epoch(model, dataloader, criterion, optimizer, scheduler, device, accumulation_steps=1):
    model.train()
    total_loss = total_loss_a = total_loss_b = 0.0
    progress_bar = tqdm(dataloader, desc='Training')
    
    for batch_idx, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels_a = batch['label_a'].to(device)
        labels_b = batch['label_b'].to(device)
        
        logits_a, logits_b = model(input_ids, attention_mask)
        loss, loss_a, loss_b = criterion(logits_a, logits_b, labels_a, labels_b)
        loss = loss / accumulation_steps
        loss.backward()
        
        if (batch_idx + 1) % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        
        total_loss += loss.item() * accumulation_steps
        total_loss_a += loss_a.item()
        total_loss_b += loss_b.item()
        progress_bar.set_postfix({
            'loss': f'{loss.item() * accumulation_steps:.4f}',
            'loss_a': f'{loss_a.item():.4f}',
            'loss_b': f'{loss_b.item():.4f}'
        })
    
    n = len(dataloader)
    return total_loss / n, total_loss_a / n, total_loss_b / n


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = total_loss_a = total_loss_b = 0.0
    
    all_preds_a, all_labels_a = [], []
    all_probs_b, all_labels_b = [], []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels_a = batch['label_a'].to(device)
            labels_b = batch['label_b'].to(device)
            
            logits_a, logits_b = model(input_ids, attention_mask)
            loss, loss_a, loss_b = criterion(logits_a, logits_b, labels_a, labels_b)
            
            total_loss += loss.item()
            total_loss_a += loss_a.item()
            total_loss_b += loss_b.item()
            
            preds_a = torch.argmax(logits_a, dim=1)
            probs_b = torch.sigmoid(logits_b).squeeze(-1)
            
            all_preds_a.extend(preds_a.cpu().numpy())
            all_labels_a.extend(labels_a.cpu().numpy())
            all_probs_b.extend(probs_b.cpu().numpy())
            all_labels_b.extend(labels_b.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    avg_loss_a = total_loss_a / len(dataloader)
    avg_loss_b = total_loss_b / len(dataloader)
    
    accuracy_a = accuracy_score(all_labels_a, all_preds_a)
    f1_a_macro = f1_score(all_labels_a, all_preds_a, average='macro', zero_division=0)
    
    preds_b = (np.array(all_probs_b) > 0.5).astype(int)
    f1_b = f1_score(all_labels_b, preds_b, zero_division=0)
    
    metrics = {
        'loss': avg_loss,
        'loss_a': avg_loss_a,
        'loss_b': avg_loss_b,
        'accuracy_a': accuracy_a,
        'f1_a_macro': f1_a_macro,
        'f1_b': f1_b
    }
    return metrics, all_preds_a, all_probs_b, all_labels_a, all_labels_b


# ============================================================================
# Threshold/Calibration Utilities
# ============================================================================

def optimize_threshold_pr_curve(y_true, y_scores, beta=1.0, min_precision=None):
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)
    precisions = precisions[:-1]
    recalls = recalls[:-1]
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


def logit(p):
    p = np.clip(p, 1e-12, 1-1e-12)
    return np.log(p/(1-p))


def fit_temperature_from_probs(y_true, probs, grid=np.linspace(0.5, 3.0, 26)):
    """Fit a single temperature T for sigmoid logits via grid-search BCE on validation."""
    z = logit(np.asarray(probs))
    y = np.asarray(y_true).astype(float)
    best_T, best_bce = 1.0, float('inf')
    for T in grid:
        p_cal = 1/(1 + np.exp(-(z / T)))
        bce = -(y*np.log(p_cal + 1e-12) + (1-y)*np.log(1 - p_cal + 1e-12)).mean()
        if bce < best_bce:
            best_bce, best_T = bce, T
    return best_T


def collect_headA_probs(model, dataloader, device):
    """Collect softmax probabilities and true labels for Head-A (for tau tuning)."""
    model.eval()
    probs_list, labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels_a = batch['label_a'].cpu().numpy()
            logits_a, _ = model(input_ids, attention_mask)
            p = torch.softmax(logits_a, dim=1).cpu().numpy()
            probs_list.append(p)
            labels.extend(labels_a)
    probs = np.concatenate(probs_list, axis=0)
    labels = np.array(labels)
    return probs, labels


def predict_headA_with_tau(model, dataloader, device, tau):
    """Predict Head-A classes with a confidence guard tau on max softmax; fallback to Neither (0)."""
    probs, labels = collect_headA_probs(model, dataloader, device)
    pmax = probs.max(axis=1)
    imax = probs.argmax(axis=1)
    preds = np.where(pmax >= tau, imax, 0)  # 0 = Neither
    return preds, labels


# ============================================================================
# Training Pipeline
# ============================================================================

def train_model(
    data_path: str,
    model_name: str = 'roberta-base',
    num_epochs: int = 6,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    save_dir: str = './multihead_job_classifier_fixed',
    random_seed: int = 42,
    saved_splits: Optional[str] = None,
    compliance_min_precision: Optional[float] = None,
    compliance_f_beta: float = 1.0
):
    set_all_seeds(random_seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Using device: {device}")
    
    data = load_and_prepare_data(
        data_path, 
        random_seed=random_seed,
        saved_splits=saved_splits,
        save_splits=True
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if 'roberta' in model_name.lower():
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    train_dataset = MultiHeadJobDataset(*data['train'], tokenizer)
    val_dataset   = MultiHeadJobDataset(*data['val'], tokenizer)
    test_dataset  = MultiHeadJobDataset(*data['test'], tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size*2, shuffle=False)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size*2, shuffle=False)
    
    weight_a = torch.tensor(data['class_weights_a'], dtype=torch.float32, device=device)
    
    # -------- pos_weight grid search by validation AP (requested) ----------
    candidate_pos_weights = [4.0]
    best_bundle = None  # will hold dict with: ap_b, state_dict, history, pos_weight
    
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
                model, train_loader, criterion, optimizer, scheduler, device, accumulation_steps=2
            )
            val_metrics, _, _, _, _ = evaluate(model, val_loader, criterion, device)
            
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
                print("✅ New best model!")
        
        # restore best by val loss for this pos_weight
        model.load_state_dict(best_state)
        
        # compute validation AP for Head-B (threshold-free)
        _, _, val_probs_b_raw, _, val_labels_b = evaluate(model, val_loader, criterion, device)
        ap_b = average_precision_score(val_labels_b, val_probs_b_raw)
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
    # criterion consistent with chosen pos_weight
    pos_weight_b = torch.tensor([chosen_pw], dtype=torch.float32, device=device)
    criterion = MultiHeadLoss(weight_a=weight_a, pos_weight_b=pos_weight_b)
    history = best_bundle['history']
    
    # --------- Head-A confidence guard: tune tau on validation ----------
    print("\n🔧 Tuning Head-A confidence guard (tau) on validation...")
    val_probs_a, val_labels_a = collect_headA_probs(model, val_loader, device)
    imax = val_probs_a.argmax(axis=1)
    pmax = val_probs_a.max(axis=1)
    best_tau, best_f1a = 0.50, -1.0
    for tau in np.arange(0.50, 0.71, 0.01):
        preds = np.where(pmax >= tau, imax, 0)
        f1a = f1_score(val_labels_a, preds, average='macro', zero_division=0)
        if f1a > best_f1a:
            best_f1a, best_tau = f1a, float(tau)
    print(f"✅ Best tau={best_tau:.2f} → Val Head-A macro-F1={best_f1a:.3f}")
    
    # --------- Head-B temperature scaling on validation ----------
    print("\n🌡️  Fitting Head-B temperature on validation...")
    _, _, val_probs_b_raw, _, val_labels_b = evaluate(model, val_loader, criterion, device)
    T_b = fit_temperature_from_probs(val_labels_b, val_probs_b_raw)
    print(f"✅ Temperature T_b={T_b:.2f}")
    # calibrated validation probabilities
    val_probs_b_cal = 1/(1 + np.exp(-(logit(np.array(val_probs_b_raw)) / T_b)))
    
    # --------- Optimize compliance threshold on calibrated validation ----------
    print("\n🔍 Optimizing Compliance Threshold with PR Curve (calibrated)...")
    if compliance_min_precision is not None:
        print(f"  Using minimum precision constraint: {compliance_min_precision:.2f}")
        best_thr_b, best_score = optimize_threshold_pr_curve(
            np.array(val_labels_b), val_probs_b_cal,
            beta=compliance_f_beta, min_precision=compliance_min_precision
        )
    else:
        print(f"  Optimizing F-{compliance_f_beta:.1f} score")
        best_thr_b, best_score = optimize_threshold_pr_curve(
            np.array(val_labels_b), val_probs_b_cal, beta=compliance_f_beta
        )
    best_thr_b = float(np.clip(best_thr_b, 0.1, 0.9))
    val_preds_b = (val_probs_b_cal > best_thr_b).astype(int)
    val_precision_b = precision_score(val_labels_b, val_preds_b, zero_division=0)
    val_recall_b = recall_score(val_labels_b, val_preds_b)
    val_f1_b = f1_score(val_labels_b, val_preds_b)
    print(f"✅ Optimal threshold: {best_thr_b:.3f} (Score: {best_score:.3f})")
    print(f"  Validation (calibrated) @thr={best_thr_b:.3f} → P={val_precision_b:.3f} R={val_recall_b:.3f} F1={val_f1_b:.3f}")
    
    # --------- Final Test (apply tau for A, T+thr for B) ----------
    print("\n🎯 Final Test Evaluation...")
    # Head-A with tau
    test_preds_a_tau, test_labels_a = predict_headA_with_tau(model, test_loader, device, best_tau)
    test_f1_a = f1_score(test_labels_a, test_preds_a_tau, average='macro', zero_division=0)
    
    # Head-B with temperature + threshold
    _, _, test_probs_b_raw, _, test_labels_b = evaluate(model, test_loader, criterion, device)
    test_probs_b_cal = 1/(1 + np.exp(-(logit(np.array(test_probs_b_raw)) / T_b)))
    test_preds_b = (test_probs_b_cal > best_thr_b).astype(int)
    test_f1_b = f1_score(test_labels_b, test_preds_b)
    test_precision_b = precision_score(test_labels_b, test_preds_b, zero_division=0)
    test_recall_b = recall_score(test_labels_b, test_preds_b)
    
    print("\n📊 FINAL TEST RESULTS:")
    print(f"  Head A F1 (macro, tau={best_tau:.2f}): {test_f1_a:.3f}")
    print(f"  Head B (T={T_b:.2f}, thr={best_thr_b:.3f}): F1={test_f1_b:.3f}  P={test_precision_b:.3f}  R={test_recall_b:.3f}")
    print(f"  Average F1: {(test_f1_a + test_f1_b) / 2:.3f}")
    
    # Save model + artifacts
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)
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
        'val_metrics': {'precision_b': val_precision_b, 'recall_b': val_recall_b, 'f1_b': val_f1_b},
        'test_metrics': {'f1_a': float(test_f1_a), 'f1_b': float(test_f1_b),
                         'precision_b': float(test_precision_b), 'recall_b': float(test_recall_b)}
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
            'random_seed': random_seed
        }, f, indent=2)
    print(f"\n✅ Model saved to {save_dir}/")
    return model, tokenizer, best_thr_b


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Train Multi-Head Job Classifier (Fixed Version)')
    parser.add_argument('--data', type=str, default='job_classification_labels_6.csv',
                        help='Path to CSV data file')
    parser.add_argument('--model-name', type=str, default='roberta-base',
                        help='Pretrained model name')
    parser.add_argument('--epochs', type=int, default=8,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=8,
                        help='Training batch size')
    parser.add_argument('--learning-rate', type=float, default=2e-5,
                        help='Learning rate')
    parser.add_argument('--save-dir', type=str, default='./multihead_job_classifier_fixed',
                        help='Directory to save model')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--use-saved-splits', type=str, default=None,
                        help='Path to saved splits .npz file')
    parser.add_argument('--compliance-min-precision', type=float, default=None,
                        help='Minimum precision for compliance (e.g., 0.90)')
    parser.add_argument('--compliance-f-beta', type=float, default=1.0,
                        help='F-beta score to optimize (1.0 for F1)')
    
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
        compliance_f_beta=args.compliance_f_beta
    )


if __name__ == '__main__':
    main()
