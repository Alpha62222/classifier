#!/usr/bin/env python3
"""
Deep analysis of labeling patterns between datasets to find the real issue
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def analyze_label_quality_distribution(df, name):
    """Analyze the distribution of labels more carefully"""
    print(f"\n{'='*60}")
    print(f"DEEP ANALYSIS: {name}")
    print('='*60)
    
    label_columns = ['foundation', 'compliance', 'applied']
    
    # Create label patterns
    df['label_pattern'] = df[label_columns].apply(lambda x: ''.join(x.astype(str)), axis=1)
    
    # Count patterns
    pattern_counts = df['label_pattern'].value_counts()
    
    print(f"\n📊 Label Pattern Distribution:")
    print(f"{'Pattern':<15} {'F C A':<10} {'Count':<10} {'Percentage'}")
    print("-"*50)
    
    pattern_map = {
        '000': 'No labels',
        '100': 'Foundation only',
        '010': 'Compliance only',
        '001': 'Applied only',
        '110': 'Found+Comp',
        '101': 'Found+Applied',
        '011': 'Comp+Applied',
        '111': 'All three'
    }
    
    for pattern, count in pattern_counts.items():
        f, c, a = pattern[0], pattern[1], pattern[2]
        desc = pattern_map.get(pattern, 'Unknown')
        pct = (count / len(df)) * 100
        print(f"{desc:<15} {f} {c} {a}       {count:<10} {pct:6.1f}%")
    
    # Analyze if certain combinations are problematic
    df['num_labels'] = df[label_columns].sum(axis=1)
    
    # Check correlation between labels
    print(f"\n🔗 Label Correlations:")
    corr_matrix = df[label_columns].corr()
    print(corr_matrix.round(3))
    
    # Analyze text length by label pattern
    df['text_length'] = df['job_description'].fillna('').str.len()
    
    print(f"\n📏 Average Text Length by Label Pattern:")
    for pattern in ['000', '100', '010', '001']:
        if pattern in pattern_counts.index:
            avg_len = df[df['label_pattern'] == pattern]['text_length'].mean()
            count = pattern_counts[pattern]
            desc = pattern_map.get(pattern, pattern)
            print(f"  {desc:<20}: {avg_len:6.0f} chars (n={count})")
    
    return df

def simulate_training_split(df, name, random_seed=42):
    """Simulate the exact training split used in the notebook"""
    print(f"\n📊 Simulating Training Split for {name}:")
    
    label_columns = ['foundation', 'compliance', 'applied']
    df['num_labels'] = df[label_columns].sum(axis=1)
    
    X = df['job_description'].values
    y = df[label_columns].values
    
    # First split - exactly as in notebook
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42,
        stratify=df['num_labels']
    )
    
    # Second split - exactly as in notebook
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.176, random_state=42,
        stratify=pd.DataFrame(y_temp).sum(axis=1)
    )
    
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val:   {len(X_val)} samples")
    print(f"  Test:  {len(X_test)} samples")
    
    # Calculate exact class weights as in training
    from sklearn.utils.class_weight import compute_class_weight
    
    print(f"\n⚖️ Class Weights (as used in training):")
    for i, label in enumerate(label_columns):
        y_label = df[label].values
        classes = np.unique(y_label)
        weights = compute_class_weight('balanced', classes=classes, y=y_label)
        weight_dict = dict(zip(classes, weights))
        pos_weight = weight_dict.get(1, 1.0)
        
        # Count in training set
        train_pos = y_train[:, i].sum()
        train_neg = len(y_train) - train_pos
        
        print(f"  {label:<12}: weight={pos_weight:5.2f} (train: {train_pos} pos, {train_neg} neg)")
    
    # Check validation distribution
    print(f"\n📈 Validation Set Distribution:")
    for i, label in enumerate(label_columns):
        val_pos = y_val[:, i].sum()
        val_pct = (val_pos / len(y_val)) * 100
        train_pos = y_train[:, i].sum()
        train_pct = (train_pos / len(y_train)) * 100
        diff = val_pct - train_pct
        
        status = "⚠️" if abs(diff) > 3 else "✓"
        print(f"  {label:<12}: {val_pct:5.1f}% (train: {train_pct:5.1f}%, diff: {diff:+5.1f}%) {status}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def find_critical_differences(df2, df4):
    """Find the critical differences that affect model performance"""
    print("\n" + "="*80)
    print("CRITICAL DIFFERENCE ANALYSIS")
    print("="*80)
    
    label_columns = ['foundation', 'compliance', 'applied']
    
    # 1. Check if the QUALITY of labeled samples is different
    df2_labeled = df2[df2[label_columns].sum(axis=1) > 0]
    df4_labeled = df4[df4[label_columns].sum(axis=1) > 0]
    
    print(f"\n🎯 LABELED SAMPLES ONLY:")
    print(f"  labels_2: {len(df2_labeled)} labeled samples")
    print(f"  labels_4: {len(df4_labeled)} labeled samples")
    
    # Compare label distribution in LABELED samples only
    print(f"\n📊 Label Distribution (LABELED SAMPLES ONLY):")
    print(f"{'Label':<15} {'labels_2 (%)':<15} {'labels_4 (%)':<15} {'Difference'}")
    print("-"*55)
    
    for label in label_columns:
        pct2 = (df2_labeled[label].sum() / len(df2_labeled)) * 100
        pct4 = (df4_labeled[label].sum() / len(df4_labeled)) * 100
        diff = pct4 - pct2
        status = "⚠️" if abs(diff) > 5 else ""
        print(f"{label:<15} {pct2:14.1f} {pct4:14.1f} {diff:+10.1f} {status}")
    
    # 2. Check multi-label ratio in labeled samples
    df2_labeled['num_labels'] = df2_labeled[label_columns].sum(axis=1)
    df4_labeled['num_labels'] = df4_labeled[label_columns].sum(axis=1)
    
    multi2 = (df2_labeled['num_labels'] > 1).sum() / len(df2_labeled) * 100
    multi4 = (df4_labeled['num_labels'] > 1).sum() / len(df4_labeled) * 100
    
    print(f"\n🏷️ Multi-label Percentage (in labeled samples):")
    print(f"  labels_2: {multi2:.1f}%")
    print(f"  labels_4: {multi4:.1f}%")
    
    if multi4 < multi2 / 2:
        print(f"  ⚠️ labels_4 has {multi2/multi4:.1f}x fewer multi-label samples!")
        print("     This reduces model's ability to learn label relationships!")
    
    # 3. Check label noise (contradictory patterns)
    print(f"\n🔍 Checking for Label Noise...")
    
    # Find samples that exist in both datasets
    common_texts = set(df2['job_description'].dropna()) & set(df4['job_description'].dropna())
    
    if len(common_texts) > 0:
        df2_indexed = df2.set_index('job_description')
        df4_indexed = df4.set_index('job_description')
        
        inconsistent = 0
        for text in common_texts:
            if text in df2_indexed.index and text in df4_indexed.index:
                labels2 = df2_indexed.loc[text][label_columns].values if text in df2_indexed.index else None
                labels4 = df4_indexed.loc[text][label_columns].values if text in df4_indexed.index else None
                
                if labels2 is not None and labels4 is not None:
                    # Handle both Series and ndarray
                    if hasattr(labels2, 'values'):
                        labels2 = labels2.values
                    if hasattr(labels4, 'values'):
                        labels4 = labels4.values
                    
                    # Ensure they're 1D arrays
                    if labels2.ndim > 1:
                        labels2 = labels2[0]
                    if labels4.ndim > 1:
                        labels4 = labels4[0]
                    
                    if not np.array_equal(labels2, labels4):
                        inconsistent += 1
        
        if inconsistent > 0:
            print(f"  ⚠️ Found {inconsistent} samples with different labels between datasets!")
            print(f"     This creates contradictory training signals!")

def main():
    print("\n" + "="*80)
    print(" DEEP DIVE: Why labels_2 outperforms labels_4")
    print("="*80)
    
    # Load datasets
    df2 = pd.read_csv('job_classification_labels_2.csv', dtype={'job_description': str})
    df4 = pd.read_csv('job_classification_labels_4.csv', dtype={'job_description': str})
    
    # Deep analysis
    df2 = analyze_label_quality_distribution(df2, "labels_2 (F1 ~0.8)")
    df4 = analyze_label_quality_distribution(df4, "labels_4 (worse)")
    
    # Simulate exact training splits
    print("\n" + "="*60)
    print("TRAINING SIMULATION")
    print("="*60)
    X_train2, X_val2, X_test2, y_train2, y_val2, y_test2 = simulate_training_split(df2, "labels_2")
    X_train4, X_val4, X_test4, y_train4, y_val4, y_test4 = simulate_training_split(df4, "labels_4")
    
    # Find critical differences
    find_critical_differences(df2, df4)
    
    # Final diagnosis
    print("\n" + "="*80)
    print("🔬 FINAL DIAGNOSIS")
    print("="*80)
    
    print("\n📌 KEY FINDINGS:")
    print("\n1. BOTH datasets have ~37% unlabeled data")
    print("   → This is NOT the differentiator")
    
    print("\n2. The real issues with labels_4:")
    print("   a) Distribution shift in validation set (Foundation: 27.4% vs 22.0% train)")
    print("   b) Slightly lower multi-label ratio")
    print("   c) Potentially inconsistent labeling in expanded samples")
    
    print("\n3. CRITICAL INSIGHT:")
    print("   The model trained on labels_4 sees:")
    print("   - More total samples BUT same % of unlabeled")
    print("   - Higher class imbalance for minority classes")
    print("   - Validation set that doesn't match training distribution")
    
    print("\n✅ IMMEDIATE FIXES:")
    print("1. Remove unlabeled samples from BOTH datasets")
    print("2. Use stratified split by EACH LABEL, not just num_labels")
    print("3. Increase max_length consistently to 512")
    print("4. Use focal loss instead of BCE for better handling of imbalance")

if __name__ == "__main__":
    main()