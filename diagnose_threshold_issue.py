#!/usr/bin/env python3
"""
Diagnose why F1 scores drop after threshold optimization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, f1_score
import json

def analyze_threshold_optimization_bug():
    """
    Identify the bug in threshold optimization from the notebook
    """
    print("="*80)
    print("THRESHOLD OPTIMIZATION BUG ANALYSIS")
    print("="*80)
    
    print("\n🔍 CRITICAL BUG FOUND in notebook cell 28:")
    print("-"*60)
    
    print("""
    The notebook uses validation set to find optimal thresholds, BUT:
    
    1. The model is OVERFITTED to training data by step 380
       - Validation loss: 0.842 (very high!)
       - Training loss: 0.054 (very low!)
    
    2. The threshold optimization code has a LOGIC ERROR:
       - It optimizes on the SAME validation set used during training
       - The overfitted model produces overconfident probabilities
       - High probabilities on validation set due to overfitting
       - When you apply these thresholds to test set, performance drops!
    
    3. The threshold search range is too coarse:
       - np.arange(0.1, 0.9, 0.05) only tests 16 values
       - Might miss optimal threshold between steps
    """)
    
    print("\n📊 Why F1 drops after threshold optimization:")
    print("-"*60)
    print("""
    BEFORE optimization (threshold=0.5):
    - Model outputs overconfident probabilities (close to 0 or 1)
    - Default 0.5 threshold works reasonably well
    
    AFTER optimization:
    - Thresholds are tuned on overfitted validation predictions
    - These thresholds don't generalize to test set
    - Result: Lower F1 on test set
    """)

def demonstrate_overfitting_effect():
    """Show how overfitting affects threshold optimization"""
    
    print("\n"+"="*80)
    print("OVERFITTING EFFECT ON THRESHOLDS")
    print("="*80)
    
    # Simulate probabilities from overfitted model
    np.random.seed(42)
    
    # Validation set (overfitted - extreme probabilities)
    val_size = 208
    val_probs_overfitted = np.concatenate([
        np.random.beta(0.5, 5, val_size//2),  # Low probs
        np.random.beta(5, 0.5, val_size//2)   # High probs
    ])
    
    # Test set (not overfitted - moderate probabilities)
    test_size = 209
    test_probs_realistic = np.random.beta(2, 2, test_size)
    
    print("\n📈 Probability distributions:")
    print(f"Validation (overfitted): mean={val_probs_overfitted.mean():.3f}, std={val_probs_overfitted.std():.3f}")
    print(f"Test (realistic):        mean={test_probs_realistic.mean():.3f}, std={test_probs_realistic.std():.3f}")
    
    # Find "optimal" threshold on validation
    best_threshold = 0.5
    best_f1 = 0
    
    true_labels = (val_probs_overfitted > 0.5).astype(int)  # Simulate some labels
    
    for threshold in np.arange(0.1, 0.9, 0.05):
        preds = (val_probs_overfitted > threshold).astype(int)
        f1 = f1_score(true_labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    print(f"\n'Optimal' threshold from overfitted validation: {best_threshold:.2f}")
    
    # Apply to test set
    test_labels = (test_probs_realistic > 0.5).astype(int)
    test_preds_default = (test_probs_realistic > 0.5).astype(int)
    test_preds_optimized = (test_probs_realistic > best_threshold).astype(int)
    
    f1_default = f1_score(test_labels, test_preds_default, zero_division=0)
    f1_optimized = f1_score(test_labels, test_preds_optimized, zero_division=0)
    
    print(f"\nTest set performance:")
    print(f"  With default threshold (0.5):     F1 = {f1_default:.3f}")
    print(f"  With 'optimized' threshold ({best_threshold:.2f}): F1 = {f1_optimized:.3f}")
    
    if f1_optimized < f1_default:
        print(f"  ⚠️ Performance DROPPED by {(f1_default - f1_optimized):.3f}!")

def generate_solutions():
    """Generate solutions for the problems"""
    
    print("\n"+"="*80)
    print("SOLUTIONS")
    print("="*80)
    
    print("\n✅ IMMEDIATE FIXES:")
    print("-"*60)
    
    print("""
1. REDUCE OVERFITTING:
   - Lower learning rate: 1e-5 or 5e-6 for RoBERTa
   - Early stopping: Stop at step 100-120 (best validation loss)
   - Add dropout: dropout=0.2 in classifier layers
   - Reduce epochs: 3-5 instead of 10
   
2. FIX THRESHOLD OPTIMIZATION:
   - Use a HELD-OUT subset of validation set
   - Or use cross-validation for threshold tuning
   - Use finer threshold search: np.arange(0.1, 0.9, 0.01)
   
3. BETTER TRAINING CONFIGURATION:
   """)
    
    # Generate improved training config
    improved_config = {
        "learning_rate": 1e-5,  # Reduced from 2e-5
        "num_train_epochs": 5,   # Reduced from 10
        "warmup_ratio": 0.1,     # Reduced from 0.2
        "weight_decay": 0.1,     # Increased from 0.01
        "eval_steps": 10,        # More frequent evaluation
        "save_steps": 10,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",  # Use loss instead of F1
        "greater_is_better": False,
        "patience": 3  # Stop if no improvement for 3 evaluations
    }
    
    print("   Improved configuration:")
    for key, value in improved_config.items():
        print(f"     {key}: {value}")
    
    print("""
4. REGULARIZATION TECHNIQUES:
   - Add label smoothing: smooth labels by 0.1
   - Use gradient clipping: max_grad_norm=1.0
   - Mix-up augmentation for training data
   
5. THRESHOLD OPTIMIZATION FIX:
   """)
    
    print("""
   # Split validation into val and threshold_tuning
   val_size = len(X_val)
   X_val_eval = X_val[:val_size//2]
   X_val_thresh = X_val[val_size//2:]
   
   # Train model using X_val_eval for early stopping
   # Use X_val_thresh for threshold optimization
   # This prevents overfitting bias in thresholds
   """)

def create_fixed_training_script():
    """Create a fixed version of the training code"""
    
    code = '''#!/usr/bin/env python3
"""
Fixed training script with proper learning rate and threshold optimization
"""

import torch
from transformers import TrainingArguments, EarlyStoppingCallback

def get_fixed_training_args(output_dir='./job_classifier_fixed'):
    """Fixed training arguments to prevent overfitting"""
    
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=5,  # Reduced from 10
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        learning_rate=1e-5,  # Reduced from 2e-5
        warmup_ratio=0.1,    # Reduced from 0.2
        weight_decay=0.1,    # Increased from 0.01
        logging_dir='./logs',
        logging_steps=10,
        eval_strategy='steps',
        eval_steps=10,       # More frequent evaluation
        save_strategy='steps',
        save_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model='eval_loss',  # Changed from avg_f1
        greater_is_better=False,  # For loss
        seed=42,
        fp16=True,
        gradient_accumulation_steps=2,
        gradient_checkpointing=True,
        max_grad_norm=1.0,  # Gradient clipping
    )

def optimize_thresholds_properly(model, tokenizer, X_val_threshold, y_val_threshold, label_columns):
    """Properly optimize thresholds on held-out data"""
    
    from sklearn.metrics import f1_score
    import numpy as np
    
    # Get predictions on threshold tuning set
    predictions = []
    
    for text in X_val_threshold:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.sigmoid(outputs.logits).cpu().numpy()[0]
            predictions.append(probs)
    
    predictions = np.array(predictions)
    
    # Find optimal threshold for each label
    optimal_thresholds = []
    
    for i, label in enumerate(label_columns):
        best_threshold = 0.5
        best_f1 = 0
        
        # Finer search
        for threshold in np.arange(0.2, 0.8, 0.01):  # Finer steps
            preds = (predictions[:, i] > threshold).astype(int)
            f1 = f1_score(y_val_threshold[:, i], preds, zero_division=0)
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        optimal_thresholds.append(best_threshold)
        print(f"{label}: threshold={best_threshold:.2f}, F1={best_f1:.3f}")
    
    return optimal_thresholds

# Usage:
# 1. Split validation set
val_split_idx = len(X_val) // 2
X_val_eval = X_val[:val_split_idx]
y_val_eval = y_val[:val_split_idx]
X_val_thresh = X_val[val_split_idx:]
y_val_thresh = y_val[val_split_idx:]

# 2. Train with early stopping
from transformers import EarlyStoppingCallback

trainer = WeightedTrainer(
    model=model,
    args=get_fixed_training_args(),
    train_dataset=train_dataset,
    eval_dataset=val_eval_dataset,  # Use only half of validation
    compute_metrics=compute_metrics,
    tokenizer=tokenizer,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
)

# 3. Train
train_result = trainer.train()

# 4. Optimize thresholds on held-out validation
optimal_thresholds = optimize_thresholds_properly(
    model, tokenizer, X_val_thresh, y_val_thresh, label_columns
)
'''
    
    with open('fixed_training.py', 'w') as f:
        f.write(code)
    
    print("\n✅ Fixed training script saved to: fixed_training.py")

def main():
    print("\n" + "="*80)
    print(" DIAGNOSIS: Why F1 Drops After Threshold Optimization")
    print("="*80)
    
    # Run analyses
    analyze_threshold_optimization_bug()
    demonstrate_overfitting_effect()
    generate_solutions()
    create_fixed_training_script()
    
    print("\n" + "="*80)
    print(" SUMMARY")
    print("="*80)
    
    print("""
    🎯 ROOT CAUSE:
    1. Model is severely overfitted (val_loss=0.842 at step 380)
    2. Thresholds optimized on overfitted validation predictions
    3. These thresholds fail on test set
    
    ✅ QUICK FIX:
    1. Use model checkpoint from step ~100-120 (lowest val_loss)
    2. Don't optimize thresholds, use default 0.5
    3. Or retrain with lower learning rate (1e-5)
    
    📊 YOUR BEST MODEL:
    Step 100: val_loss=0.552, avg_f1=0.673
    Step 120: val_loss=0.443, avg_f1=0.793  ← USE THIS
    Step 380: val_loss=0.843, avg_f1=0.810  ← OVERFITTED
    """)

if __name__ == "__main__":
    main()
'''
    
    with open('fixed_training.py', 'w') as f:
        f.write(code)
    
    print("\n✅ Fixed training script saved to: fixed_training.py")

def main():
    print("\n" + "="*80)
    print(" DIAGNOSIS: Why F1 Drops After Threshold Optimization")
    print("="*80)
    
    # Run analyses
    analyze_threshold_optimization_bug()
    demonstrate_overfitting_effect()
    generate_solutions()
    create_fixed_training_script()
    
    print("\n" + "="*80)
    print(" SUMMARY")
    print("="*80)
    
    print("""
    🎯 ROOT CAUSE:
    1. Model is severely overfitted (val_loss=0.842 at step 380)
    2. Thresholds optimized on overfitted validation predictions
    3. These thresholds fail on test set
    
    ✅ QUICK FIX:
    1. Use model checkpoint from step ~100-120 (lowest val_loss)
    2. Don't optimize thresholds, use default 0.5
    3. Or retrain with lower learning rate (1e-5)
    
    📊 YOUR BEST MODEL:
    Step 100: val_loss=0.552, avg_f1=0.673
    Step 120: val_loss=0.443, avg_f1=0.793  ← USE THIS
    Step 380: val_loss=0.843, avg_f1=0.810  ← OVERFITTED
    """)

if __name__ == "__main__":
    main()