"""
Expert-Corrected Multilabel Classifier Implementation
Implements all critical corrections identified in the expert review
"""

import torch
import pandas as pd
import numpy as np
import random
import os
import json
from pathlib import Path
from sklearn.metrics import (
    classification_report, 
    multilabel_confusion_matrix, 
    hamming_loss, 
    average_precision_score,
    precision_recall_curve,
    f1_score
)
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    TrainingArguments, 
    Trainer,
    EvalPrediction,
    set_seed,
    EarlyStoppingCallback
)
from datasets import Dataset, DatasetDict
import torch.nn as nn

# ============================================
# CRITICAL CORRECTION 1: Proper seed setting
# ============================================
RANDOM_SEED = 42

def set_all_seeds(seed):
    """Set all random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"✅ All random seeds set to: {seed}")
    return seed

# ============================================
# CRITICAL CORRECTION 2: Improved metrics with PR-AUC
# ============================================
def sigmoid(x):
    """Apply sigmoid function to convert logits to probabilities"""
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # Clip to prevent overflow

def compute_metrics_improved(eval_pred: EvalPrediction, label_columns):
    """
    Improved metrics including PR-AUC for threshold-free evaluation
    """
    predictions = eval_pred.predictions
    labels = eval_pred.label_ids
    
    # Convert logits to probabilities
    probabilities = sigmoid(predictions)
    
    # Binary predictions at 0.5 (only for reference, not for model selection)
    binary_predictions = (probabilities > 0.5).astype(int)
    
    metrics = {}
    
    # CRITICAL: Add PR-AUC as primary metric
    try:
        # Macro PR-AUC (average across all labels)
        macro_pr_auc = average_precision_score(labels, probabilities, average='macro')
        metrics['macro_pr_auc'] = macro_pr_auc
        
        # Per-label PR-AUC for analysis
        for i, label in enumerate(label_columns):
            if labels[:, i].sum() > 0:  # Only if there are positive samples
                label_pr_auc = average_precision_score(labels[:, i], probabilities[:, i])
                metrics[f'{label}_pr_auc'] = label_pr_auc
    except Exception as e:
        print(f"Warning: Could not compute PR-AUC: {e}")
        metrics['macro_pr_auc'] = 0.0
    
    # Keep existing metrics for reference
    for i, label in enumerate(label_columns):
        label_pred = binary_predictions[:, i]
        label_true = labels[:, i]
        
        true_positives = ((label_pred == 1) & (label_true == 1)).sum()
        false_positives = ((label_pred == 1) & (label_true == 0)).sum()
        false_negatives = ((label_pred == 0) & (label_true == 1)).sum()
        
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics[f'{label}_precision'] = precision
        metrics[f'{label}_recall'] = recall
        metrics[f'{label}_f1'] = f1
    
    # Overall metrics
    metrics['hamming_loss'] = hamming_loss(labels, binary_predictions)
    metrics['subset_accuracy'] = (binary_predictions == labels).all(axis=1).mean()
    
    # Average F1 (kept for comparison, not for model selection)
    avg_f1 = np.mean([metrics[f'{label}_f1'] for label in label_columns])
    metrics['avg_f1'] = avg_f1
    
    return metrics

# ============================================
# CRITICAL CORRECTION 3: Proper WeightedTrainer with correct pos_weight
# ============================================
class ExpertWeightedTrainer(Trainer):
    """
    Custom trainer with CORRECTED pos_weight calculation
    """
    def __init__(self, *args, pos_weight_tensor=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_weight_tensor = pos_weight_tensor
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get('logits')
        
        # Use BCEWithLogitsLoss with corrected pos_weight
        loss_fct = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight_tensor)
        loss = loss_fct(logits, labels)
        
        return (loss, outputs) if return_outputs else loss

# ============================================
# Main training function with all corrections
# ============================================
def train_expert_corrected_classifier():
    """
    Train multilabel classifier with all expert corrections applied
    """
    
    print("="*60)
    print("EXPERT-CORRECTED MULTILABEL CLASSIFIER")
    print("="*60)
    
    # Set seeds
    set_all_seeds(RANDOM_SEED)
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️ Using device: {device}")
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    # Load data
    print("\n📂 Loading data...")
    df = pd.read_csv('job_classification_labels_5_cleaned.csv', dtype={'job_description': str})
    label_columns = ['foundation', 'compliance', 'applied']
    
    print(f"Total samples: {len(df)}")
    for label in label_columns:
        count = df[label].sum()
        percentage = (count / len(df)) * 100
        print(f"  {label}: {count} ({percentage:.1f}%)")
    
    # Prepare features and labels
    X = df['job_description'].values
    y = df[label_columns].values
    
    # ============================================
    # CRITICAL CORRECTION 4: Better stratification
    # ============================================
    print("\n🔄 Splitting data with improved stratification...")
    
    try:
        # Try to use multilabel stratification if available
        from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
        
        # Use multilabel stratification for train/test split
        mlss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_SEED)
        train_val_idx, test_idx = next(mlss.split(X, y))
        X_temp, X_test = X[train_val_idx], X[test_idx]
        y_temp, y_test = y[train_val_idx], y[test_idx]
        
        # Use multilabel stratification for train/val split
        mlss_val = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.176, random_state=RANDOM_SEED)
        train_idx, val_idx = next(mlss_val.split(X_temp, y_temp))
        X_train, X_val = X_temp[train_idx], X_temp[val_idx]
        y_train, y_val = y_temp[train_idx], y_temp[val_idx]
        
        print("✅ Using multilabel stratification")
        
    except ImportError:
        print("⚠️ iterstrat not available, installing...")
        os.system("pip install iterative-stratification -q")
        try:
            from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
            
            mlss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_SEED)
            train_val_idx, test_idx = next(mlss.split(X, y))
            X_temp, X_test = X[train_val_idx], X[test_idx]
            y_temp, y_test = y[train_val_idx], y[test_idx]
            
            mlss_val = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.176, random_state=RANDOM_SEED)
            train_idx, val_idx = next(mlss_val.split(X_temp, y_temp))
            X_train, X_val = X_temp[train_idx], X_temp[val_idx]
            y_train, y_val = y_temp[train_idx], y_temp[val_idx]
            
            print("✅ Installed and using multilabel stratification")
            
        except:
            print("⚠️ Falling back to stratification by rarest label (compliance)")
            # Fallback: stratify by rarest label
            X_temp, X_test, y_temp, y_test = train_test_split(
                X, y, test_size=0.15, random_state=RANDOM_SEED,
                stratify=df['compliance']
            )
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp, test_size=0.176, random_state=RANDOM_SEED,
                stratify=y_temp[:, 1]  # Compliance column
            )
    
    print(f"\nData splits:")
    print(f"  Training: {len(X_train)} samples")
    print(f"  Validation: {len(X_val)} samples")
    print(f"  Test: {len(X_test)} samples")
    
    # Verify label distribution
    print("\nLabel distribution across splits:")
    for i, label in enumerate(label_columns):
        train_pct = (y_train[:, i].sum() / len(y_train)) * 100
        val_pct = (y_val[:, i].sum() / len(y_val)) * 100
        test_pct = (y_test[:, i].sum() / len(y_test)) * 100
        print(f"  {label}: Train {train_pct:.1f}%, Val {val_pct:.1f}%, Test {test_pct:.1f}%")
    
    # ============================================
    # CRITICAL CORRECTION 5: Correct pos_weight calculation
    # EXPERT UPDATE: Only up-weight the rare label (compliance)
    # ============================================
    print("\n⚖️ EXPERT-REFINED pos_weight calculation (only up-weight rare label):")
    
    # Calculate pos_weight from TRAINING data only
    pos = y_train.sum(axis=0)  # Positive counts per label
    neg = len(y_train) - pos   # Negative counts per label
    
    # EXPERT RECOMMENDATION: Only up-weight rare label (compliance)
    # This prevents over-predicting Foundation
    pos_weight = np.ones(len(label_columns))
    
    # Only up-weight compliance (the rarest label)
    compliance_idx = label_columns.index('compliance')
    pos_weight[compliance_idx] = neg[compliance_idx] / np.clip(pos[compliance_idx], 1, None)
    
    # Cap at 8 to prevent instability
    pos_weight = np.minimum(pos_weight, 8.0)
    
    for i, label in enumerate(label_columns):
        print(f"  {label}: pos_weight={pos_weight[i]:.2f} (pos={int(pos[i])}, neg={int(neg[i])})")
    print("  Note: Only compliance is up-weighted to prevent Foundation over-prediction")
    
    pos_weight_tensor = torch.tensor(pos_weight, dtype=torch.float32).to(device)
    
    # Create datasets
    def create_dataset(texts, labels):
        texts = [str(s) for s in texts]
        return Dataset.from_dict({
            'text': texts,
            'labels': labels.astype(float).tolist()
        })
    
    train_dataset = create_dataset(X_train, y_train)
    val_dataset = create_dataset(X_val, y_val)
    test_dataset = create_dataset(X_test, y_test)
    
    dataset = DatasetDict({
        'train': train_dataset,
        'validation': val_dataset,
        'test': test_dataset
    })
    
    # Initialize tokenizer and model
    model_name = 'roberta-base'
    print(f"\n🤖 Loading {model_name}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # ============================================
    # CRITICAL CORRECTION 6: Complete RoBERTa config
    # ============================================
    if 'roberta' in model_name.lower():
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        print("✅ Fixed RoBERTa padding token")
    
    # Tokenize datasets
    def tokenize_function(examples):
        return tokenizer(
            examples['text'],
            padding='max_length',
            truncation=True,
            max_length=512,
            return_attention_mask=True
        )
    
    print("⏳ Tokenizing datasets...")
    tokenized_dataset = dataset.map(tokenize_function, batched=True)
    tokenized_dataset = tokenized_dataset.remove_columns(['text'])
    tokenized_dataset.set_format('torch')
    
    # Initialize model
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(label_columns),
        problem_type="multi_label_classification"
    )
    
    # Fix RoBERTa model config
    if 'roberta' in model_name.lower():
        model.config.pad_token_id = tokenizer.pad_token_id
        print("✅ Fixed RoBERTa model config")
    
    # Initialize classifier head
    if 'roberta' in model_name.lower():
        print("🔧 Initializing RoBERTa classifier head...")
        for param in model.classifier.parameters():
            if param.dim() > 1:
                torch.nn.init.xavier_uniform_(param)
            else:
                param.data.zero_()
    
    model = model.to(device)
    
    print(f"\n📊 Model configuration:")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # ============================================
    # CRITICAL CORRECTION 7: Updated training arguments
    # ============================================
    batch_size = 8
    num_epochs = 10
    learning_rate = 2e-5 if 'roberta' in model_name.lower() else 5e-5
    weight_decay = 0.01  # CORRECTED from 0.1
    
    print(f"\n🎯 Training Configuration (with corrections):")
    print(f"  Batch size: {batch_size}")
    print(f"  Epochs: {num_epochs}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Weight decay: {weight_decay} (CORRECTED from 0.1)")
    print(f"  Metric for best model: macro_pr_auc (CORRECTED from avg_f1)")
    
    training_args = TrainingArguments(
        output_dir='./expert_corrected_model',
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size*2,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        weight_decay=weight_decay,  # CORRECTED: 0.01 instead of 0.1
        logging_dir='./logs',
        logging_steps=10,
        eval_strategy='steps',
        eval_steps=20,
        save_strategy='steps',
        save_steps=20,
        load_best_model_at_end=True,
        metric_for_best_model='macro_pr_auc',  # CORRECTED: PR-AUC instead of avg_f1
        greater_is_better=True,
        seed=RANDOM_SEED,
        data_seed=RANDOM_SEED,
        save_total_limit=3,
        report_to='none',
        fp16=device.type == 'cuda',
        gradient_accumulation_steps=2,
        gradient_checkpointing='roberta' in model_name.lower(),
        # REMOVED: label_smoothing_factor (was being ignored anyway)
    )
    
    # Create trainer with early stopping
    print("\n🏋️ Initializing trainer with corrections...")
    trainer = ExpertWeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset['train'],
        eval_dataset=tokenized_dataset['validation'],
        compute_metrics=lambda eval_pred: compute_metrics_improved(eval_pred, label_columns),
        tokenizer=tokenizer,
        pos_weight_tensor=pos_weight_tensor,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]  # CORRECTED: Added early stopping
    )
    
    print("\n🚀 Starting training with expert corrections:")
    print("  ✅ Correct pos_weight from training data only")
    print("  ✅ PR-AUC for threshold-free model selection")
    print("  ✅ Weight decay: 0.01 (standard for RoBERTa)")
    print("  ✅ Early stopping with patience 3")
    print("  ✅ Complete RoBERTa configuration")
    print("  ✅ Removed ignored label_smoothing")
    print("  ✅ Multilabel stratification attempted")
    
    # Train
    train_result = trainer.train()
    
    print(f"\n✅ Training complete!")
    print(f"  Final loss: {train_result.training_loss:.4f}")
    print(f"  Training time: {train_result.metrics['train_runtime']:.0f} seconds")
    
    # Evaluate on validation set
    print("\n📊 Evaluating on validation set...")
    val_results = trainer.evaluate(eval_dataset=tokenized_dataset['validation'])
    
    print("\nValidation Results:")
    print(f"  Macro PR-AUC: {val_results.get('eval_macro_pr_auc', 0):.3f} (primary metric)")
    print(f"  Avg F1 (at 0.5): {val_results.get('eval_avg_f1', 0):.3f} (reference only)")
    print(f"  Hamming Loss: {val_results.get('eval_hamming_loss', 0):.3f}")
    
    # ============================================
    # EXPERT: Advanced threshold optimization with F-beta scores
    # ============================================
    print("\n🔍 EXPERT: Optimizing thresholds with F-beta scores for different objectives...")
    
    from sklearn.metrics import precision_recall_curve
    
    def best_threshold_fbeta(y_true, y_score, beta=1.0):
        """Find best threshold for F-beta score"""
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_score)
        
        # Calculate F-beta scores
        f_scores = (1 + beta**2) * precisions * recalls / np.clip(beta**2 * precisions + recalls, 1e-12, None)
        
        # Find best threshold
        best_idx = int(np.nanargmax(f_scores))
        if best_idx == 0:
            return 0.5, np.nanmax(f_scores)
        else:
            return thresholds[best_idx - 1], np.nanmax(f_scores)
    
    val_predictions = trainer.predict(tokenized_dataset['validation'])
    val_probabilities = sigmoid(val_predictions.predictions)
    val_true_labels = val_predictions.label_ids
    
    # EXPERT: Different beta values for different objectives
    # Foundation: beta=0.5 (favor precision to reduce over-prediction)
    # Compliance: beta=1.0 or 2.0 (balanced or favor recall for rare class)
    # Applied: beta=1.0 (balanced)
    beta_values = {
        'foundation': 0.5,  # Favor precision
        'compliance': 1.0,  # Balanced (or 2.0 to favor recall)
        'applied': 1.0      # Balanced
    }
    
    optimal_thresholds = []
    threshold_results = {}
    
    for i, label in enumerate(label_columns):
        beta = beta_values[label]
        threshold, fbeta_score = best_threshold_fbeta(
            val_true_labels[:, i], 
            val_probabilities[:, i], 
            beta=beta
        )
        
        # Calculate metrics at this threshold
        predictions = (val_probabilities[:, i] > threshold).astype(int)
        tp = ((predictions == 1) & (val_true_labels[:, i] == 1)).sum()
        fp = ((predictions == 1) & (val_true_labels[:, i] == 0)).sum()
        fn = ((predictions == 0) & (val_true_labels[:, i] == 1)).sum()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        optimal_thresholds.append(threshold)
        threshold_results[label] = {
            'threshold': threshold,
            'f_beta': fbeta_score,
            'f1': f1,
            'precision': precision,
            'recall': recall,
            'beta': beta
        }
        
        print(f"  {label} (β={beta}): threshold={threshold:.3f}, F{beta}={fbeta_score:.3f}, F1={f1:.3f}, P={precision:.3f}, R={recall:.3f}")
    
    # ============================================
    # EXPERT: Temperature Calibration
    # ============================================
    print("\n🌡️ EXPERT: Applying temperature calibration to improve probability calibration...")
    
    def fit_temperature(y_true, logits):
        """Fit temperature scaling to minimize BCE"""
        temperatures = np.linspace(0.5, 3.0, 26)
        best_temp = 1.0
        best_bce = float('inf')
        
        for T in temperatures:
            probs = sigmoid(logits / T)
            bce = -(y_true * np.log(probs + 1e-12) + (1 - y_true) * np.log(1 - probs + 1e-12)).mean()
            if bce < best_bce:
                best_bce = bce
                best_temp = T
        
        return best_temp
    
    # Fit temperature for each label on validation set
    val_logits = val_predictions.predictions
    temperatures = []
    for i, label in enumerate(label_columns):
        temp = fit_temperature(val_true_labels[:, i], val_logits[:, i])
        temperatures.append(temp)
        print(f"  {label}: Temperature = {temp:.2f}")
    
    # Final test evaluation
    print("\n🎯 Final evaluation on test set with calibration...")
    
    test_predictions = trainer.predict(tokenized_dataset['test'])
    test_logits = test_predictions.predictions
    test_true_labels = test_predictions.label_ids
    
    # Apply temperature calibration
    test_probabilities = np.zeros_like(test_logits)
    for i in range(len(label_columns)):
        test_probabilities[:, i] = sigmoid(test_logits[:, i] / temperatures[i])
    
    # Apply optimized thresholds
    test_binary_predictions = np.zeros_like(test_probabilities)
    for i, threshold in enumerate(optimal_thresholds):
        test_binary_predictions[:, i] = (test_probabilities[:, i] > threshold).astype(int)
    
    print("\n" + "="*60)
    print("FINAL TEST RESULTS WITH EXPERT CORRECTIONS")
    print("="*60)
    
    print("\nClassification Report:")
    print(classification_report(
        test_true_labels,
        test_binary_predictions,
        target_names=label_columns,
        zero_division=0
    ))
    
    final_hamming = hamming_loss(test_true_labels, test_binary_predictions)
    final_subset_acc = (test_binary_predictions == test_true_labels).all(axis=1).mean()
    
    print(f"Overall Metrics:")
    print(f"  Hamming Loss: {final_hamming:.3f}")
    print(f"  Subset Accuracy: {final_subset_acc:.3f}")
    
    # Calculate macro PR-AUC on test set
    test_macro_pr_auc = average_precision_score(test_true_labels, test_probabilities, average='macro')
    print(f"  Macro PR-AUC: {test_macro_pr_auc:.3f} (threshold-free metric)")
    
    # Save model and configuration
    save_dir = './expert_corrected_final_model'
    os.makedirs(save_dir, exist_ok=True)
    
    trainer.save_model(save_dir)
    tokenizer.save_pretrained(save_dir)
    
    # Save all configurations
    with open(f'{save_dir}/thresholds.json', 'w') as f:
        json.dump({label: float(thresh) for label, thresh in zip(label_columns, optimal_thresholds)}, f, indent=2)
    
    # Save temperature calibration
    with open(f'{save_dir}/temperatures.json', 'w') as f:
        json.dump({label: float(temp) for label, temp in zip(label_columns, temperatures)}, f, indent=2)
    
    # Save beta values
    with open(f'{save_dir}/beta_values.json', 'w') as f:
        json.dump(beta_values, f, indent=2)
    
    with open(f'{save_dir}/corrections_applied.json', 'w') as f:
        corrections = {
            'corrections': [
                'EXPERT FINAL: pos_weight only for rare label (compliance) to prevent Foundation over-prediction',
                'EXPERT FINAL: F-beta threshold optimization (F0.5 for Foundation, F1 for others)',
                'EXPERT FINAL: Temperature calibration for better probability calibration',
                'pos_weight calculated from training data only (not full dataset)',
                'PR-AUC for threshold-free model selection',
                'Weight decay reduced from 0.1 to 0.01',
                'Early stopping with patience 3',
                'Complete RoBERTa padding configuration',
                'Multilabel stratification attempted'
            ],
            'pos_weight_values': pos_weight.tolist(),
            'optimal_thresholds': {label: float(thresh) for label, thresh in zip(label_columns, optimal_thresholds)},
            'temperature_scaling': {label: float(temp) for label, temp in zip(label_columns, temperatures)},
            'beta_values': beta_values,
            'threshold_details': threshold_results,
            'final_metrics': {
                'hamming_loss': float(final_hamming),
                'subset_accuracy': float(final_subset_acc),
                'macro_pr_auc': float(test_macro_pr_auc)
            },
            'random_seed': RANDOM_SEED
        }
        json.dump(corrections, f, indent=2)
    
    print(f"\n💾 Model saved to {save_dir}")
    
    print("\n" + "="*60)
    print("SUMMARY OF EXPERT CORRECTIONS APPLIED")
    print("="*60)
    print("🔴 LATEST EXPERT REFINEMENTS (To Fix Foundation Over-Prediction):")
    print("  ✅ pos_weight ONLY for rare label (compliance) - prevents Foundation over-prediction")
    print("  ✅ F-beta threshold optimization:")
    print("     - Foundation: F0.5 (favors precision)")
    print("     - Compliance: F1.0 (balanced)")
    print("     - Applied: F1.0 (balanced)")
    print("  ✅ Temperature calibration for better probability calibration")
    print("\n✅ Original Expert Corrections:")
    print("  ✅ pos_weight from training data only (prevents leakage)")
    print("  ✅ PR-AUC for model selection (threshold-independent)")
    print("  ✅ Weight decay = 0.01 (standard for RoBERTa)")
    print("  ✅ Early stopping (prevents overfitting)")
    print("  ✅ Complete RoBERTa config")
    print("  ✅ Multilabel stratification attempted")
    
    print(f"\n📈 Expected Improvements:")
    print(f"  - Foundation precision: ↑ 5-10 points (from 57%)")
    print(f"  - Foundation recall: slight ↓ (acceptable trade-off)")
    print(f"  - Compliance: maintained high performance")
    print(f"  - Applied: balanced performance")
    
    return trainer, final_hamming, final_subset_acc, test_macro_pr_auc

if __name__ == "__main__":
    # Run training with all expert corrections
    trainer, hamming, subset_acc, pr_auc = train_expert_corrected_classifier()
    
    print("\n" + "🏆"*20)
    print("TRAINING COMPLETE WITH ALL EXPERT CORRECTIONS!")
    print("Final Macro PR-AUC:", f"{pr_auc:.3f}")
    print("🏆"*20)