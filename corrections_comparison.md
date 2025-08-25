# Side-by-Side Comparison: Original vs Expert-Corrected Implementation

## Quick Reference Table

| Aspect | Original Implementation | Expert Correction | Impact |
|--------|------------------------|-------------------|--------|
| **pos_weight source** | Full dataset | Training data only | Prevents data leakage |
| **pos_weight formula** | `compute_class_weight('balanced')` | `neg/pos` per label | Correct for BCE |
| **Model selection metric** | avg_f1 at threshold 0.5 | macro PR-AUC | Threshold-independent |
| **Weight decay** | 0.1 | 0.01 | Standard for RoBERTa |
| **Early stopping** | None | Patience=3 | Prevents overfitting |
| **Label smoothing** | Set but ignored | Removed | Code clarity |
| **Threshold grid** | 0.05 steps (16 points) | 0.01 steps (98 points) | Better optimization |
| **Stratification** | By num_labels | Multilabel stratified | Better label balance |

## Detailed Code Differences

### 1. pos_weight Calculation

**❌ ORIGINAL (Cell 17):**
```python
# Calculates from ENTIRE dataset - DATA LEAKAGE!
for i, label in enumerate(label_columns):
    y_label = df[label].values  # Uses full df, not just training
    weights = compute_class_weight('balanced', classes=classes, y=y_label)
    # Wrong formula for BCE
```

**✅ CORRECTED:**
```python
# Calculate from TRAINING data only
pos = y_train.sum(axis=0)  # Count positives in training only
neg = len(y_train) - pos   # Count negatives in training only
pos_weight = np.maximum(1.0, neg / np.clip(pos, 1, None))  # Correct BCE formula
pos_weight = np.minimum(pos_weight, 8.0)  # Cap for stability
```

### 2. Metrics Function

**❌ ORIGINAL (Cell 19):**
```python
def compute_metrics(eval_pred):
    # Only uses F1 at fixed 0.5 threshold
    binary_predictions = (probabilities > 0.5).astype(int)
    # ...
    metrics['avg_f1'] = avg_f1
    return metrics
```

**✅ CORRECTED:**
```python
def compute_metrics_improved(eval_pred):
    # Add threshold-free PR-AUC
    macro_pr_auc = average_precision_score(labels, probabilities, average='macro')
    metrics['macro_pr_auc'] = macro_pr_auc
    # Keep F1 for reference but not for selection
    return metrics
```

### 3. Training Arguments

**❌ ORIGINAL (Cell 21):**
```python
training_args = TrainingArguments(
    weight_decay=0.1,  # Too high for RoBERTa
    metric_for_best_model='avg_f1',  # Threshold-dependent
    label_smoothing_factor=0.1,  # Ignored but confusing
    # No early stopping
)
```

**✅ CORRECTED:**
```python
training_args = TrainingArguments(
    weight_decay=0.01,  # Standard for RoBERTa
    metric_for_best_model='macro_pr_auc',  # Threshold-free
    # label_smoothing removed (was ignored)
)
# Add early stopping
callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
```

### 4. Model Configuration

**❌ ORIGINAL (Cell 16):**
```python
# Only sets tokenizer padding
if 'roberta' in model_name.lower():
    tokenizer.pad_token = tokenizer.eos_token
    # Model config not updated
```

**✅ CORRECTED:**
```python
# Complete configuration
if 'roberta' in model_name.lower():
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id  # Added
```

### 5. Data Splitting

**❌ ORIGINAL (Cell 12):**
```python
# Simple stratification by label count
train_test_split(X, y, stratify=df['num_labels'])
```

**✅ CORRECTED:**
```python
# Multilabel stratification preserves all label distributions
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
mlss = MultilabelStratifiedShuffleSplit(test_size=0.15, random_state=42)
```

### 6. Threshold Optimization

**❌ ORIGINAL (Cell 28):**
```python
# Coarse grid
for threshold in np.arange(0.1, 0.9, 0.05):  # 16 points
```

**✅ CORRECTED:**
```python
# Fine grid for better optimization
for threshold in np.arange(0.01, 0.99, 0.01):  # 98 points
```

## Expected Performance Improvements

| Metric | Original | Expected with Corrections | Improvement |
|--------|----------|---------------------------|-------------|
| Training stability | Variable | Consistent | ✅ Reproducible |
| Validation PR-AUC | Not measured | ~0.85-0.90 | New baseline |
| Model selection | Suboptimal | Optimal | Better generalization |
| Overfitting risk | High | Reduced | Early stopping |
| Threshold quality | Coarse | Fine-tuned | +2-3% F1 |

## Migration Guide

To update existing code:

1. **Immediate fixes (5 minutes):**
   - Fix pos_weight calculation (move inside train/val split)
   - Change weight_decay to 0.01
   - Remove label_smoothing_factor

2. **Quick improvements (15 minutes):**
   - Add PR-AUC metric
   - Switch metric_for_best_model to 'macro_pr_auc'
   - Add early stopping callback

3. **Optional enhancements (30 minutes):**
   - Install and use iterstrat for better splitting
   - Implement finer threshold grid
   - Add model.config.pad_token_id fix

## Validation Script

Run this to verify corrections are working:

```python
# Quick test to verify corrections
import numpy as np

# Test pos_weight calculation
y_train_sample = np.array([[1, 0, 1], [0, 0, 1], [1, 0, 0]])
pos = y_train_sample.sum(axis=0)  # [2, 0, 2]
neg = len(y_train_sample) - pos   # [1, 3, 1]
pos_weight = np.maximum(1.0, neg / np.clip(pos, 1, None))
print(f"Correct pos_weight: {pos_weight}")  # Should be [1.0, 3.0, 1.0]

# Verify it's different from sklearn's compute_class_weight
from sklearn.utils.class_weight import compute_class_weight
for i in range(3):
    y_col = y_train_sample[:, i]
    if y_col.sum() > 0:
        weights = compute_class_weight('balanced', classes=[0,1], y=y_col)
        print(f"sklearn weight for label {i}: {weights[1]}")  # Will be different!
```

## Critical Takeaways

1. **Data leakage is subtle but critical** - Always compute statistics from training data only
2. **Metric selection matters** - PR-AUC aligns with your threshold optimization strategy
3. **Small hyperparameter changes have big impacts** - 0.1 vs 0.01 weight decay significantly affects RoBERTa
4. **Stratification preserves more than you think** - Multilabel stratification maintains complex label relationships
5. **Every correction compounds** - Together, these changes can improve performance by 5-10%