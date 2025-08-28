"""
Script to analyze model confidence scores and understand threshold issues
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
from sklearn.model_selection import train_test_split
import json

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def analyze_confidence_distribution(model_path='./final_job_classifier'):
    """Analyze confidence score distributions to understand why thresholds are extreme"""
    
    print("="*70)
    print("CONFIDENCE SCORE ANALYSIS")
    print("="*70)
    
    # Load model
    print("\nLoading model and data...")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # Fix for RoBERTa
    if model.config.model_type == 'roberta':
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    # Load data
    df = pd.read_csv('job_classification_labels_6_cleaned.csv', dtype={'job_description': str})
    label_columns = ['foundation', 'compliance', 'applied']
    
    # Split data same way as training
    X = df['job_description'].values
    y = df[label_columns].values
    df['num_labels'] = df[label_columns].sum(axis=1)
    
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, 
        stratify=df['num_labels']
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.176, random_state=42,
        stratify=pd.DataFrame(y_temp).sum(axis=1)
    )
    
    # Get predictions for validation and test sets
    print("\nGetting model predictions...")
    
    def get_predictions(texts, labels):
        all_probs = []
        batch_size = 8
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:min(i+batch_size, len(texts))]
            inputs = tokenizer(
                list(batch_texts),
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors='pt'
            ).to(device)
            
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits.cpu().numpy()
                probs = sigmoid(logits)
                all_probs.append(probs)
        
        return np.vstack(all_probs)
    
    val_probs = get_predictions(X_val, y_val)
    test_probs = get_predictions(X_test, y_test)
    
    # Analyze confidence distributions
    print("\n" + "="*70)
    print("CONFIDENCE DISTRIBUTION BY LABEL")
    print("="*70)
    
    # Load optimal thresholds
    with open(f'{model_path}/thresholds.json', 'r') as f:
        thresholds = json.load(f)
    
    for i, label in enumerate(label_columns):
        print(f"\n{label.upper()}:")
        print("-"*50)
        
        # Validation set statistics
        val_positives = val_probs[y_val[:, i] == 1, i]
        val_negatives = val_probs[y_val[:, i] == 0, i]
        
        print(f"Validation Set:")
        print(f"  Positive samples (y=1): {len(val_positives)}")
        if len(val_positives) > 0:
            print(f"    Mean confidence: {val_positives.mean():.3f}")
            print(f"    Median confidence: {np.median(val_positives):.3f}")
            print(f"    Min/Max: {val_positives.min():.3f} / {val_positives.max():.3f}")
        
        print(f"  Negative samples (y=0): {len(val_negatives)}")
        if len(val_negatives) > 0:
            print(f"    Mean confidence: {val_negatives.mean():.3f}")
            print(f"    Median confidence: {np.median(val_negatives):.3f}")
            print(f"    Min/Max: {val_negatives.min():.3f} / {val_negatives.max():.3f}")
        
        # Test set statistics
        test_positives = test_probs[y_test[:, i] == 1, i]
        test_negatives = test_probs[y_test[:, i] == 0, i]
        
        print(f"\nTest Set:")
        print(f"  Positive samples (y=1): {len(test_positives)}")
        if len(test_positives) > 0:
            print(f"    Mean confidence: {test_positives.mean():.3f}")
            print(f"    Median confidence: {np.median(test_positives):.3f}")
            print(f"    Min/Max: {test_positives.min():.3f} / {test_positives.max():.3f}")
        
        print(f"  Negative samples (y=0): {len(test_negatives)}")
        if len(test_negatives) > 0:
            print(f"    Mean confidence: {test_negatives.mean():.3f}")
            print(f"    Median confidence: {np.median(test_negatives):.3f}")
            
        print(f"\n  Optimal Threshold: {thresholds[label]:.3f}")
        
        # Check separation quality
        if len(val_positives) > 0 and len(val_negatives) > 0:
            separation = val_positives.mean() - val_negatives.mean()
            print(f"  Separation (pos_mean - neg_mean): {separation:.3f}")
            
            if separation < 0.2:
                print("  ⚠️  POOR SEPARATION - Model struggles to distinguish this label")
            elif thresholds[label] < 0.25:
                print("  ⚠️  EXTREMELY LOW THRESHOLD - Model outputs are miscalibrated")
            elif thresholds[label] > 0.75:
                print("  ⚠️  EXTREMELY HIGH THRESHOLD - Model is overconfident")
    
    # Check for distribution shift between validation and test
    print("\n" + "="*70)
    print("CONFIDENCE DISTRIBUTION SHIFT (Val vs Test)")
    print("="*70)
    
    for i, label in enumerate(label_columns):
        val_mean = val_probs[:, i].mean()
        test_mean = test_probs[:, i].mean()
        shift = test_mean - val_mean
        
        print(f"{label:12} | Val: {val_mean:.3f} | Test: {test_mean:.3f} | Shift: {shift:+.3f}")
        
        if abs(shift) > 0.05:
            print(f"             ⚠️  Significant distribution shift detected!")
    
    # Analyze new vs old data
    print("\n" + "="*70)
    print("CONFIDENCE ON NEW (last 200) vs OLD DATA")
    print("="*70)
    
    # Get indices for new vs old data in test set
    test_indices = np.arange(len(df))[len(X_train) + len(X_val):]
    new_data_indices = test_indices[test_indices >= (len(df) - 200)]
    old_data_indices = test_indices[test_indices < (len(df) - 200)]
    
    # Map to test set indices
    test_new_mask = np.array([i in new_data_indices for i in range(len(X_train) + len(X_val), len(df))])
    test_old_mask = ~test_new_mask
    
    if test_new_mask.sum() > 0 and test_old_mask.sum() > 0:
        for i, label in enumerate(label_columns):
            old_conf = test_probs[test_old_mask, i].mean()
            new_conf = test_probs[test_new_mask, i].mean()
            diff = new_conf - old_conf
            
            print(f"{label:12} | Old: {old_conf:.3f} | New: {new_conf:.3f} | Diff: {diff:+.3f}")
            
            if abs(diff) > 0.05:
                print(f"             ⚠️  Model behaves differently on new data!")
    
    # Plot confidence distributions
    print("\n📊 Saving confidence distribution plots...")
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for i, (label, ax) in enumerate(zip(label_columns, axes)):
        # Plot validation distributions
        val_pos = val_probs[y_val[:, i] == 1, i]
        val_neg = val_probs[y_val[:, i] == 0, i]
        
        if len(val_pos) > 0:
            ax.hist(val_pos, bins=30, alpha=0.5, label=f'Val Positive (n={len(val_pos)})', color='green')
        if len(val_neg) > 0:
            ax.hist(val_neg, bins=30, alpha=0.5, label=f'Val Negative (n={len(val_neg)})', color='red')
        
        # Add threshold line
        ax.axvline(x=thresholds[label], color='black', linestyle='--', label=f'Threshold: {thresholds[label]:.2f}')
        
        ax.set_xlabel('Confidence Score')
        ax.set_ylabel('Count')
        ax.set_title(f'{label.upper()} - Confidence Distribution')
        ax.legend()
        ax.set_xlim(0, 1)
    
    plt.tight_layout()
    plt.savefig('confidence_distributions.png', dpi=150, bbox_inches='tight')
    print("  Saved to: confidence_distributions.png")
    plt.show()
    
    return val_probs, test_probs, y_val, y_test

if __name__ == "__main__":
    # Check if model exists
    import os
    if not os.path.exists('./final_job_classifier'):
        print("⚠️  Model directory './final_job_classifier' not found!")
        print("   Please train the model first using the notebook.")
    else:
        val_probs, test_probs, y_val, y_test = analyze_confidence_distribution()
        
        print("\n" + "="*70)
        print("KEY INSIGHTS:")
        print("="*70)
        print("""
Based on the confidence analysis:

1. If Applied threshold is 0.10:
   - Model outputs very low confidence for Applied label
   - Likely due to poor feature learning or miscalibration
   
2. If confidence distributions overlap heavily:
   - Model cannot distinguish between positive/negative samples
   - Need more training data or better features
   
3. If test confidence differs from validation:
   - Distribution shift between validation and test
   - The new 200 labels have different characteristics

RECOMMENDATIONS:
- Set minimum threshold at 0.25 (never optimize below this)
- Use temperature scaling for calibration
- Consider retraining with focal loss for better calibration
- Analyze errors specifically on the new 200 samples
""")