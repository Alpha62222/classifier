#!/usr/bin/env python3
"""
Improved Multi-Label Job Classification with Advanced Techniques
- Data augmentation for minority classes
- Focal loss for imbalanced learning
- Aggressive threshold optimization
- Better hyperparameters
"""

import torch
import pandas as pd
import numpy as np
import random
import os
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, 
    multilabel_confusion_matrix, 
    hamming_loss,
    precision_recall_curve,
    f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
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
import torch.nn.functional as F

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
    print(f"✅ All random seeds set to: {seed}")
    return seed

# Set seeds
RANDOM_SEED = set_all_seeds(RANDOM_SEED)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n🖥️  Using device: {device}")
if device.type == 'cuda':
    print(f"   GPU: {torch.cuda.get_device_name(0)}")

# ============================================
# STEP 1: LOAD AND ANALYZE DATA
# ============================================
print("\n" + "="*60)
print("STEP 1: LOADING DATA")
print("="*60)

df = pd.read_csv('job_classification_labels_4_cleaned.csv', dtype={'job_description': str})
label_columns = ['foundation', 'compliance', 'applied']

print(f"📊 Dataset Overview:")
print(f"Total jobs: {len(df)}")
print(f"\n📈 Label Distribution:")
for label in label_columns:
    count = df[label].sum()
    percentage = (count / len(df)) * 100
    print(f"  {label:15} : {count:4} jobs ({percentage:.1f}%)")

# ============================================
# STEP 2: DATA AUGMENTATION FOR MINORITY CLASSES
# ============================================
print("\n" + "="*60)
print("STEP 2: DATA AUGMENTATION")
print("="*60)

def augment_text_simple(text, num_augmentations=2):
    """Simple text augmentation through synonym replacement and paraphrasing patterns"""
    # Handle NaN or None values
    if pd.isna(text) or text is None:
        return []
    
    text = str(text)  # Ensure text is string
    augmented_texts = []
    
    # Augmentation patterns
    replacements = [
        ("developing", "building"),
        ("creating", "developing"),
        ("working on", "focusing on"),
        ("responsible for", "in charge of"),
        ("experience with", "proficiency in"),
        ("required", "necessary"),
        ("preferred", "desired"),
        ("ML", "machine learning"),
        ("AI", "artificial intelligence"),
        ("models", "algorithms"),
        ("deploy", "implement"),
        ("production", "production environment"),
        ("research", "investigate"),
        ("analyze", "examine"),
        ("optimize", "improve"),
    ]
    
    for _ in range(num_augmentations):
        aug_text = text
        # Apply random replacements
        for old, new in random.sample(replacements, min(3, len(replacements))):
            if random.random() > 0.5:
                aug_text = aug_text.replace(old, new)
        
        # Add slight variations
        if random.random() > 0.5:
            aug_text = aug_text.replace(". ", ". Additionally, ", 1)
        
        augmented_texts.append(aug_text)
    
    return augmented_texts

# Augment minority classes
print("🔄 Augmenting minority classes...")
augmented_rows = []

for idx, row in df.iterrows():
    # Always keep original
    augmented_rows.append(row.to_dict())
    
    # Augment compliance (most minority)
    if row['compliance'] == 1:
        aug_texts = augment_text_simple(row['job_description'], num_augmentations=3)
        for aug_text in aug_texts:
            new_row = row.to_dict()
            new_row['job_description'] = aug_text
            augmented_rows.append(new_row)
    
    # Augment foundation (second minority)
    elif row['foundation'] == 1:
        aug_texts = augment_text_simple(row['job_description'], num_augmentations=1)
        for aug_text in aug_texts:
            new_row = row.to_dict()
            new_row['job_description'] = aug_text
            augmented_rows.append(new_row)

# Create augmented dataframe
df_augmented = pd.DataFrame(augmented_rows)
print(f"✅ Original samples: {len(df)}")
print(f"✅ Augmented samples: {len(df_augmented)}")

print(f"\n📈 New Label Distribution:")
for label in label_columns:
    count = df_augmented[label].sum()
    percentage = (count / len(df_augmented)) * 100
    print(f"  {label:15} : {count:4} jobs ({percentage:.1f}%)")

# ============================================
# STEP 3: PREPARE DATA SPLITS
# ============================================
print("\n" + "="*60)
print("STEP 3: DATA PREPARATION")
print("="*60)

X = df_augmented['job_description'].values
y = df_augmented[label_columns].values

# Split with stratification
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=RANDOM_SEED, 
    stratify=df_augmented[label_columns].sum(axis=1)
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.176, random_state=RANDOM_SEED,
    stratify=pd.DataFrame(y_temp).sum(axis=1)
)

print(f"📦 Data Split:")
print(f"  Training:   {len(X_train)} samples")
print(f"  Validation: {len(X_val)} samples")
print(f"  Test:       {len(X_test)} samples")

# ============================================
# STEP 4: CREATE DATASETS
# ============================================
print("\n" + "="*60)
print("STEP 4: CREATING DATASETS")
print("="*60)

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

print("✅ Datasets created")

# ============================================
# STEP 5: INITIALIZE MODEL AND TOKENIZER
# ============================================
print("\n" + "="*60)
print("STEP 5: MODEL INITIALIZATION")
print("="*60)

model_name = 'roberta-base'
print(f"🤖 Loading {model_name}...")

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.pad_token_id = tokenizer.eos_token_id

def tokenize_function(examples):
    return tokenizer(
        examples['text'],
        padding='max_length',
        truncation=True,
        max_length=512,  # Increased for better context
        return_attention_mask=True
    )

print("⏳ Tokenizing datasets...")
tokenized_dataset = dataset.map(tokenize_function, batched=True)
tokenized_dataset = tokenized_dataset.remove_columns(['text'])
tokenized_dataset.set_format('torch')

# ============================================
# STEP 6: CALCULATE CLASS WEIGHTS
# ============================================
print("\n" + "="*60)
print("STEP 6: CLASS WEIGHTS")
print("="*60)

class_weights = []
for i, label in enumerate(label_columns):
    y_label = df_augmented[label].values
    classes = np.unique(y_label)
    weights = compute_class_weight('balanced', classes=classes, y=y_label)
    weight_dict = dict(zip(classes, weights))
    pos_weight = weight_dict.get(1, 1.0)
    class_weights.append(pos_weight)
    print(f"  {label}: Positive weight = {pos_weight:.2f}")

pos_weight_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)

# ============================================
# STEP 7: INITIALIZE MODEL WITH IMPROVEMENTS
# ============================================
print("\n" + "="*60)
print("STEP 7: MODEL CONFIGURATION")
print("="*60)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=len(label_columns),
    problem_type="multi_label_classification",
    hidden_dropout_prob=0.2,  # Increased dropout
    attention_probs_dropout_prob=0.2  # Increased dropout
)

# Initialize classifier head
for param in model.classifier.parameters():
    if param.dim() > 1:
        torch.nn.init.xavier_uniform_(param)
    else:
        param.data.zero_()

model = model.to(device)
print(f"✅ Model configured with enhanced dropout")

# ============================================
# STEP 8: FOCAL LOSS IMPLEMENTATION
# ============================================
print("\n" + "="*60)
print("STEP 8: FOCAL LOSS")
print("="*60)

class FocalLoss(nn.Module):
    def __init__(self, gamma=2, pos_weight=None):
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight
        
    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none', pos_weight=self.pos_weight
        )
        pt = torch.exp(-BCE_loss)
        F_loss = (1-pt)**self.gamma * BCE_loss
        return F_loss.mean()

class FocalTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss_fct = FocalLoss(gamma=2, pos_weight=pos_weight_tensor)
        loss = loss_fct(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss

print("✅ Focal loss configured")

# ============================================
# STEP 9: METRICS
# ============================================
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def compute_metrics(eval_pred: EvalPrediction):
    predictions = eval_pred.predictions
    labels = eval_pred.label_ids
    
    probabilities = sigmoid(predictions)
    binary_predictions = (probabilities > 0.5).astype(int)
    
    metrics = {}
    
    for i, label in enumerate(label_columns):
        label_pred = binary_predictions[:, i]
        label_true = labels[:, i]
        
        tp = ((label_pred == 1) & (label_true == 1)).sum()
        fp = ((label_pred == 1) & (label_true == 0)).sum()
        fn = ((label_pred == 0) & (label_true == 1)).sum()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics[f'{label}_precision'] = precision
        metrics[f'{label}_recall'] = recall
        metrics[f'{label}_f1'] = f1
    
    metrics['hamming_loss'] = hamming_loss(labels, binary_predictions)
    metrics['subset_accuracy'] = (binary_predictions == labels).all(axis=1).mean()
    metrics['avg_f1'] = np.mean([metrics[f'{label}_f1'] for label in label_columns])
    
    # Weighted F1 for model selection
    support = [labels[:, i].sum() for i in range(len(label_columns))]
    weighted_f1 = sum(metrics[f'{label}_f1'] * s for label, s in zip(label_columns, support)) / sum(support)
    metrics['f1_weighted'] = weighted_f1
    
    return metrics

# ============================================
# STEP 10: TRAINING CONFIGURATION
# ============================================
print("\n" + "="*60)
print("STEP 10: TRAINING CONFIGURATION")
print("="*60)

batch_size = 16  # Increased from 8
num_epochs = 15

training_args = TrainingArguments(
    output_dir='./improved_job_classifier',
    num_train_epochs=num_epochs,
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size*2,
    learning_rate=5e-6,  # Lower learning rate
    warmup_steps=100,  # Fixed warmup
    weight_decay=0.1,  # Higher regularization
    label_smoothing_factor=0.1,  # Reduce overconfidence
    logging_dir='./logs',
    logging_steps=10,
    eval_strategy='steps',
    eval_steps=30,
    save_strategy='steps',
    save_steps=30,
    load_best_model_at_end=True,
    metric_for_best_model='f1_weighted',  # Use weighted F1
    greater_is_better=True,
    seed=RANDOM_SEED,
    data_seed=RANDOM_SEED,
    save_total_limit=3,
    report_to='none',
    fp16=device.type == 'cuda',
    gradient_accumulation_steps=2,  # Effective batch = 32
    max_grad_norm=0.5,  # Gradient clipping
)

print(f"📋 Training Configuration:")
print(f"  Effective batch size: {batch_size * 2}")
print(f"  Learning rate: {training_args.learning_rate}")
print(f"  Warmup steps: {training_args.warmup_steps}")
print(f"  Weight decay: {training_args.weight_decay}")
print(f"  Label smoothing: {training_args.label_smoothing_factor}")

# ============================================
# STEP 11: INITIALIZE TRAINER
# ============================================
print("\n" + "="*60)
print("STEP 11: TRAINER INITIALIZATION")
print("="*60)

trainer = FocalTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset['train'],
    eval_dataset=tokenized_dataset['validation'],
    compute_metrics=compute_metrics,
    tokenizer=tokenizer,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=5)]
)

print("✅ Trainer initialized with Focal Loss and Early Stopping")

# ============================================
# STEP 12: TRAINING
# ============================================
print("\n" + "="*60)
print("STEP 12: TRAINING")
print("="*60)

print("🚀 Starting training...")
train_result = trainer.train()

print(f"\n✅ Training complete!")
print(f"  Final training loss: {train_result.training_loss:.4f}")
print(f"  Total steps: {train_result.global_step}")

# ============================================
# STEP 13: AGGRESSIVE THRESHOLD OPTIMIZATION
# ============================================
print("\n" + "="*60)
print("STEP 13: THRESHOLD OPTIMIZATION")
print("="*60)

print("🔍 Finding optimal thresholds...")

val_predictions = trainer.predict(tokenized_dataset['validation'])
val_probabilities = sigmoid(val_predictions.predictions)
val_true_labels = val_predictions.label_ids

optimal_thresholds = []
threshold_results = {}

# Define target metrics per label
threshold_targets = {
    'foundation': {'target': 'f1', 'min_precision': 0.70},
    'compliance': {'target': 'f1', 'min_recall': 0.90},
    'applied': {'target': 'f1', 'min_recall': 0.75}
}

for i, label in enumerate(label_columns):
    print(f"\n  Optimizing {label}...")
    best_threshold = 0.5
    best_score = 0
    target_config = threshold_targets[label]
    
    # Try more granular thresholds
    for threshold in np.arange(0.05, 0.95, 0.01):
        predictions = (val_probabilities[:, i] > threshold).astype(int)
        
        tp = ((predictions == 1) & (val_true_labels[:, i] == 1)).sum()
        fp = ((predictions == 1) & (val_true_labels[:, i] == 0)).sum()
        fn = ((predictions == 0) & (val_true_labels[:, i] == 1)).sum()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # Check constraints
        if 'min_precision' in target_config and precision < target_config['min_precision']:
            continue
        if 'min_recall' in target_config and recall < target_config['min_recall']:
            continue
        
        # Update best if better
        if f1 > best_score:
            best_score = f1
            best_threshold = threshold
            best_precision = precision
            best_recall = recall
    
    optimal_thresholds.append(best_threshold)
    threshold_results[label] = {
        'threshold': best_threshold, 
        'f1': best_score,
        'precision': best_precision,
        'recall': best_recall
    }
    
    print(f"    Optimal threshold: {best_threshold:.2f}")
    print(f"    F1: {best_score:.3f} (P: {best_precision:.3f}, R: {best_recall:.3f})")

# ============================================
# FINAL EVALUATION
# ============================================
print("\n" + "="*60)
print("FINAL TEST SET EVALUATION")
print("="*60)

test_predictions = trainer.predict(tokenized_dataset['test'])
test_probabilities = sigmoid(test_predictions.predictions)
test_true_labels = test_predictions.label_ids

# Apply optimized thresholds
test_binary_predictions = np.zeros_like(test_probabilities)
for i, threshold in enumerate(optimal_thresholds):
    test_binary_predictions[:, i] = (test_probabilities[:, i] > threshold).astype(int)

print("\n📊 Final Test Results:")
print("-" * 50)
print(classification_report(
    test_true_labels, 
    test_binary_predictions, 
    target_names=label_columns,
    zero_division=0
))

final_hamming = hamming_loss(test_true_labels, test_binary_predictions)
final_subset_acc = (test_binary_predictions == test_true_labels).all(axis=1).mean()

print(f"\n📈 Overall Metrics:")
print(f"  Hamming Loss:    {final_hamming:.3f}")
print(f"  Subset Accuracy: {final_subset_acc:.3f}")

# Calculate average F1
avg_f1 = 0
for i, label in enumerate(label_columns):
    true = test_true_labels[:, i]
    pred = test_binary_predictions[:, i]
    f1 = f1_score(true, pred)
    avg_f1 += f1

avg_f1 /= len(label_columns)
print(f"  Average F1:      {avg_f1:.3f}")

# ============================================
# SAVE MODEL AND CONFIGURATION
# ============================================
print("\n" + "="*60)
print("SAVING MODEL")
print("="*60)

save_dir = './improved_final_model'
os.makedirs(save_dir, exist_ok=True)

trainer.save_model(save_dir)
tokenizer.save_pretrained(save_dir)

# Save thresholds
with open(f'{save_dir}/thresholds.json', 'w') as f:
    json.dump({label: float(thresh) for label, thresh in zip(label_columns, optimal_thresholds)}, f, indent=2)

# Save results
results = {
    'test_metrics': {
        'hamming_loss': float(final_hamming),
        'subset_accuracy': float(final_subset_acc),
        'average_f1': float(avg_f1)
    },
    'threshold_optimization': threshold_results,
    'training_config': {
        'seed': RANDOM_SEED,
        'model': model_name,
        'batch_size': batch_size,
        'learning_rate': training_args.learning_rate,
        'epochs': num_epochs,
        'augmented_samples': len(df_augmented),
        'original_samples': len(df)
    }
}

with open(f'{save_dir}/results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"✅ Model saved to {save_dir}")

print("\n" + "="*60)
print("🎉 COMPLETE!")
print("="*60)
print(f"Final Average F1 Score: {avg_f1:.3f}")
print(f"Improvement areas implemented:")
print("  ✅ Data augmentation for minority classes")
print("  ✅ Focal loss for imbalance")
print("  ✅ Aggressive threshold optimization")
print("  ✅ Better hyperparameters")
print("  ✅ Early stopping")
print("  ✅ Gradient clipping")
print("  ✅ Label smoothing")