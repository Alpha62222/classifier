#!/usr/bin/env python3
"""
Single-Label Classification for Job Descriptions
Trains 3 separate binary classifiers (one for each label) instead of a single multilabel model.
This allows comparison with the multilabel approach.
"""

import torch
import pandas as pd
import numpy as np
import random
import os
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score, accuracy_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    TrainingArguments, 
    Trainer,
    EvalPrediction,
    set_seed
)
from datasets import Dataset, DatasetDict
import time

# ============================================
# REPRODUCIBILITY SETTINGS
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
    return seed

# ============================================
# CONFIGURATION
# ============================================
MODEL_NAME = 'roberta-base'
BATCH_SIZE = 8
NUM_EPOCHS = 8
MAX_LENGTH = 512
LEARNING_RATE = 2e-5
WARMUP_RATIO = 0.2

# Set seeds
RANDOM_SEED = set_all_seeds(RANDOM_SEED)

# Check device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️  Using device: {device}")
if device.type == 'cuda':
    print(f"   GPU: {torch.cuda.get_device_name(0)}")

# ============================================
# DATA LOADING AND PREPARATION
# ============================================
print("\n📊 Loading data...")
df = pd.read_csv('job_classification_labels_5_cleaned.csv', dtype={'job_description': str})
print(f"Total samples: {len(df)}")

label_columns = ['foundation', 'compliance', 'applied']

# Data analysis
print("\n📈 Label Distribution:")
for label in label_columns:
    count = df[label].sum()
    percentage = (count / len(df)) * 100
    print(f"  {label:12}: {count:4} jobs ({percentage:.1f}%)")

# Prepare features and labels
X = df['job_description'].values
y = df[label_columns].values

# Add num_labels column for stratification
df['num_labels'] = df[label_columns].sum(axis=1)

# Split data: 70% train, 15% validation, 15% test (same as multilabel)
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, 
    stratify=df['num_labels']
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.176, random_state=42,
    stratify=pd.DataFrame(y_temp).sum(axis=1)
)

print(f"\n📦 Data Split:")
print(f"  Training:   {len(X_train)} samples")
print(f"  Validation: {len(X_val)} samples")
print(f"  Test:       {len(X_test)} samples")

# ============================================
# TOKENIZER SETUP
# ============================================
print(f"\n🤖 Loading tokenizer: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Fix for RoBERTa
if 'roberta' in MODEL_NAME.lower():
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

# ============================================
# TRAINING FUNCTIONS
# ============================================
def create_binary_dataset(X, y_full, label_idx):
    """Create dataset for binary classification of a single label"""
    # Extract binary labels for this specific label
    y_binary = y_full[:, label_idx]
    
    texts = [str(s) for s in X]
    labels = y_binary.astype(int).tolist()
    
    return Dataset.from_dict({
        'text': texts,
        'labels': labels
    })

def tokenize_function(examples):
    """Tokenize text with truncation and padding"""
    return tokenizer(
        examples['text'],
        padding='max_length',
        truncation=True,
        max_length=MAX_LENGTH,
        return_attention_mask=True
    )

def compute_metrics_binary(eval_pred: EvalPrediction):
    """Compute metrics for binary classification"""
    predictions = eval_pred.predictions
    labels = eval_pred.label_ids
    
    # Get predicted class (argmax for binary classification)
    preds = np.argmax(predictions, axis=-1)
    
    # Calculate metrics
    precision = precision_score(labels, preds, zero_division=0)
    recall = recall_score(labels, preds, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)
    accuracy = accuracy_score(labels, preds)
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'accuracy': accuracy
    }

def train_binary_classifier(label_name, label_idx, X_train, y_train, X_val, y_val):
    """Train a binary classifier for a single label"""
    print(f"\n{'='*60}")
    print(f" Training Binary Classifier for: {label_name.upper()}")
    print(f"{'='*60}")
    
    # Calculate class weights for this label
    positive_count = y_train[:, label_idx].sum()
    negative_count = len(y_train) - positive_count
    pos_weight = negative_count / positive_count if positive_count > 0 else 1.0
    
    print(f"Positive samples: {positive_count} ({positive_count/len(y_train)*100:.1f}%)")
    print(f"Negative samples: {negative_count} ({negative_count/len(y_train)*100:.1f}%)")
    print(f"Class weight for positive: {pos_weight:.2f}")
    
    # Create datasets
    train_dataset = create_binary_dataset(X_train, y_train, label_idx)
    val_dataset = create_binary_dataset(X_val, y_val, label_idx)
    
    # Create DatasetDict
    dataset = DatasetDict({
        'train': train_dataset,
        'validation': val_dataset
    })
    
    # Tokenize
    tokenized_dataset = dataset.map(tokenize_function, batched=True)
    tokenized_dataset = tokenized_dataset.remove_columns(['text'])
    tokenized_dataset.set_format('torch')
    
    # Initialize model
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,  # Binary classification
        problem_type="single_label_classification"
    )
    
    # Initialize classifier head for RoBERTa
    if 'roberta' in MODEL_NAME.lower():
        for param in model.classifier.parameters():
            if param.dim() > 1:
                torch.nn.init.xavier_uniform_(param)
            else:
                param.data.zero_()
    
    model = model.to(device)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=f'./single_label_{label_name}_model',
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE*2,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=0.01,
        logging_steps=10,
        eval_strategy='steps',
        eval_steps=20,
        save_strategy='steps',
        save_steps=20,
        load_best_model_at_end=True,
        metric_for_best_model='f1',
        greater_is_better=True,
        seed=RANDOM_SEED,
        data_seed=RANDOM_SEED,
        save_total_limit=2,
        report_to='none',
        fp16=device.type == 'cuda',
        gradient_accumulation_steps=2,
        gradient_checkpointing='roberta' in MODEL_NAME.lower(),
        disable_tqdm=False,
        logging_dir=f'./logs_{label_name}'
    )
    
    # Custom trainer with class weights
    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.get('logits')
            
            # Apply class weights
            weight = torch.tensor([1.0, pos_weight], dtype=torch.float32).to(device)
            loss_fct = torch.nn.CrossEntropyLoss(weight=weight)
            loss = loss_fct(logits.view(-1, 2), labels.view(-1))
            
            return (loss, outputs) if return_outputs else loss
    
    # Initialize trainer
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset['train'],
        eval_dataset=tokenized_dataset['validation'],
        compute_metrics=compute_metrics_binary,
        tokenizer=tokenizer,
    )
    
    # Train
    print(f"\n🚀 Starting training for {label_name}...")
    start_time = time.time()
    train_result = trainer.train()
    training_time = time.time() - start_time
    
    print(f"✅ Training complete for {label_name}")
    print(f"   Training loss: {train_result.training_loss:.4f}")
    print(f"   Training time: {training_time:.1f} seconds")
    
    # Evaluate on validation
    eval_results = trainer.evaluate()
    
    print(f"\n📊 Validation Results for {label_name}:")
    print(f"   Precision: {eval_results['eval_precision']:.3f}")
    print(f"   Recall:    {eval_results['eval_recall']:.3f}")
    print(f"   F1:        {eval_results['eval_f1']:.3f}")
    print(f"   Accuracy:  {eval_results['eval_accuracy']:.3f}")
    
    # Save model
    model_save_path = f'./single_label_models/{label_name}_classifier'
    os.makedirs(model_save_path, exist_ok=True)
    trainer.save_model(model_save_path)
    tokenizer.save_pretrained(model_save_path)
    
    return trainer, eval_results

def evaluate_on_test(trainer, label_name, label_idx, X_test, y_test):
    """Evaluate a trained classifier on test set"""
    # Create test dataset
    test_dataset = create_binary_dataset(X_test, y_test, label_idx)
    
    # Tokenize
    tokenized_test = test_dataset.map(tokenize_function, batched=False)
    tokenized_test = tokenized_test.remove_columns(['text'])
    tokenized_test.set_format('torch')
    
    # Predict
    predictions = trainer.predict(tokenized_test)
    
    # Get predicted classes
    y_pred = np.argmax(predictions.predictions, axis=-1)
    y_true = y_test[:, label_idx]
    
    # Calculate metrics
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'predictions': y_pred,
        'true_labels': y_true
    }

# ============================================
# MAIN TRAINING LOOP
# ============================================
print("\n" + "="*60)
print(" STARTING SINGLE-LABEL CLASSIFICATION TRAINING")
print("="*60)

results = {}
trainers = {}

# Train a binary classifier for each label
for idx, label in enumerate(label_columns):
    trainer, val_results = train_binary_classifier(
        label, idx, X_train, y_train, X_val, y_val
    )
    trainers[label] = trainer
    results[label] = {'validation': val_results}

# ============================================
# TEST SET EVALUATION
# ============================================
print("\n" + "="*60)
print(" FINAL TEST SET EVALUATION")
print("="*60)

# Evaluate each classifier on test set
for idx, label in enumerate(label_columns):
    test_results = evaluate_on_test(
        trainers[label], label, idx, X_test, y_test
    )
    results[label]['test'] = test_results

# ============================================
# COMPARISON TABLE
# ============================================
print("\n" + "="*60)
print(" SINGLE-LABEL CLASSIFICATION RESULTS SUMMARY")
print("="*60)

print("\n📊 Test Set Performance Comparison:")
print("-" * 60)
print(f"{'Label':<12} {'Precision':<10} {'Recall':<10} {'F1':<10} {'Accuracy':<10}")
print("-" * 60)

for label in label_columns:
    test_res = results[label]['test']
    print(f"{label:<12} {test_res['precision']:<10.3f} {test_res['recall']:<10.3f} "
          f"{test_res['f1']:<10.3f} {test_res['accuracy']:<10.3f}")

# Calculate average metrics
avg_precision = np.mean([results[label]['test']['precision'] for label in label_columns])
avg_recall = np.mean([results[label]['test']['recall'] for label in label_columns])
avg_f1 = np.mean([results[label]['test']['f1'] for label in label_columns])

print("-" * 60)
print(f"{'AVERAGE':<12} {avg_precision:<10.3f} {avg_recall:<10.3f} "
      f"{avg_f1:<10.3f}")

# Show confusion matrices
print("\n📊 Confusion Matrices (Test Set):")
print("-" * 60)
for label in label_columns:
    cm = results[label]['test']['confusion_matrix']
    print(f"\n{label.upper()}:")
    print("  Predicted")
    print("      0    1")
    print(f"  0  {cm[0,0]:4} {cm[0,1]:4}")
    print(f"  1  {cm[1,0]:4} {cm[1,1]:4}")
    
    # Calculate additional metrics
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    print(f"  Specificity: {specificity:.3f}")

# ============================================
# MULTILABEL COMPARISON
# ============================================
print("\n" + "="*60)
print(" COMPARISON WITH MULTILABEL APPROACH")
print("="*60)

print("""
📝 Multilabel Results from Notebook (for reference):
--------------------------------------------------
              precision    recall  f1-score
  foundation       0.66      0.46      0.54
  compliance       1.00      0.87      0.93
     applied       0.72      0.90      0.80
     
   Average F1:      0.75
   Hamming Loss:    0.178
   Subset Accuracy: 0.701
""")

print("\n📊 Single-Label Results (this script):")
print("-" * 50)
print(f"Average F1: {avg_f1:.3f}")
print(f"Average Precision: {avg_precision:.3f}")
print(f"Average Recall: {avg_recall:.3f}")

# Analyze combined predictions
print("\n🔍 Analysis of Combined Predictions:")

# Combine predictions from all classifiers
combined_predictions = np.zeros((len(X_test), len(label_columns)))
for idx, label in enumerate(label_columns):
    combined_predictions[:, idx] = results[label]['test']['predictions']

# Calculate metrics similar to multilabel
from sklearn.metrics import hamming_loss
hamming = hamming_loss(y_test, combined_predictions)
subset_acc = (combined_predictions == y_test).all(axis=1).mean()

print(f"Hamming Loss (when combining all 3 classifiers): {hamming:.3f}")
print(f"Subset Accuracy (exact match for all labels): {subset_acc:.3f}")

# Count prediction patterns
print("\n📈 Prediction Patterns:")
num_labels_predicted = combined_predictions.sum(axis=1)
for i in range(4):
    count = (num_labels_predicted == i).sum()
    percentage = (count / len(X_test)) * 100
    print(f"Jobs predicted with {i} label(s): {count:3} ({percentage:.1f}%)")

# Save results
results_file = './single_label_results.json'
with open(results_file, 'w') as f:
    # Convert numpy arrays to lists for JSON serialization
    json_results = {}
    for label in label_columns:
        json_results[label] = {
            'validation': {k: float(v) if isinstance(v, (np.floating, float)) else v 
                          for k, v in results[label]['validation'].items()},
            'test': {
                'precision': float(results[label]['test']['precision']),
                'recall': float(results[label]['test']['recall']),
                'f1': float(results[label]['test']['f1']),
                'accuracy': float(results[label]['test']['accuracy']),
                'confusion_matrix': results[label]['test']['confusion_matrix'].tolist()
            }
        }
    
    final_summary = {
        'results': json_results,
        'summary': {
            'average_precision': float(avg_precision),
            'average_recall': float(avg_recall),
            'average_f1': float(avg_f1),
            'hamming_loss': float(hamming),
            'subset_accuracy': float(subset_acc)
        },
        'config': {
            'model': MODEL_NAME,
            'batch_size': BATCH_SIZE,
            'epochs': NUM_EPOCHS,
            'max_length': MAX_LENGTH,
            'learning_rate': LEARNING_RATE,
            'random_seed': RANDOM_SEED
        }
    }
    json.dump(final_summary, f, indent=2)

print(f"\n✅ Results saved to: {results_file}")

print("\n" + "="*60)
print(" KEY INSIGHTS")
print("="*60)

print("""
🔍 Observations from Single-Label vs Multi-Label:

1. **Performance Differences**: Compare the F1 scores above to see which 
   approach works better for each label.

2. **Training Time**: Single-label requires training 3 separate models,
   which takes ~3x longer but may allow for label-specific optimization.

3. **Independence**: Single-label classifiers make independent decisions,
   which may be beneficial when labels are not strongly correlated.

4. **Threshold Optimization**: Single-label uses softmax probabilities
   (automatic threshold at 0.5), while multi-label can optimize thresholds
   per label.

5. **Memory Usage**: Single-label requires 3x the storage space for models.
""")

print("\n✅ Script execution complete!")