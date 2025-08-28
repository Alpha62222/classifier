"""
Diagnostic script to identify issues in multilabel classification
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import json

def analyze_data_issues(csv_path):
    """Comprehensive analysis of data issues"""
    
    # Load data
    df = pd.read_csv(csv_path, dtype={'job_description': str})
    label_columns = ['foundation', 'compliance', 'applied']
    
    print("="*70)
    print("DATA DIAGNOSTIC REPORT")
    print("="*70)
    
    # 1. Check for duplicates
    print("\n1. DUPLICATE ANALYSIS:")
    print("-"*50)
    duplicates = df['job_description'].duplicated().sum()
    print(f"Total samples: {len(df)}")
    print(f"Duplicate job descriptions: {duplicates}")
    if duplicates > 0:
        print("⚠️  WARNING: Duplicates found! This can cause data leakage.")
        dup_texts = df[df['job_description'].duplicated(keep=False)]['job_description'].value_counts()
        print(f"Most duplicated text appears {dup_texts.iloc[0]} times")
    
    # 2. Multi-label pattern analysis
    print("\n2. MULTI-LABEL PATTERNS:")
    print("-"*50)
    df['num_labels'] = df[label_columns].sum(axis=1)
    for n_labels in range(4):
        count = (df['num_labels'] == n_labels).sum()
        pct = count / len(df) * 100
        print(f"Samples with {n_labels} labels: {count:4d} ({pct:5.1f}%)")
    
    # 3. Label co-occurrence
    print("\n3. LABEL CO-OCCURRENCE:")
    print("-"*50)
    for i, label1 in enumerate(label_columns):
        for j, label2 in enumerate(label_columns):
            if i < j:
                both = ((df[label1] == 1) & (df[label2] == 1)).sum()
                if both > 0:
                    print(f"{label1} & {label2}: {both} samples")
    
    # 4. Check text length distribution
    print("\n4. TEXT LENGTH ANALYSIS:")
    print("-"*50)
    df['text_length'] = df['job_description'].str.len()
    print(f"Mean length: {df['text_length'].mean():.0f} characters")
    print(f"Median length: {df['text_length'].median():.0f} characters")
    print(f"Min length: {df['text_length'].min():.0f} characters")
    print(f"Max length: {df['text_length'].max():.0f} characters")
    
    # Check if short texts correlate with specific labels
    short_texts = df[df['text_length'] < 100]
    if len(short_texts) > 0:
        print(f"\n⚠️  {len(short_texts)} very short texts (<100 chars)")
        for label in label_columns:
            short_label_pct = short_texts[label].mean() * 100
            overall_label_pct = df[label].mean() * 100
            if abs(short_label_pct - overall_label_pct) > 10:
                print(f"   {label}: {short_label_pct:.1f}% (vs {overall_label_pct:.1f}% overall)")
    
    # 5. Check for data leakage in splits
    print("\n5. DATA SPLIT LEAKAGE CHECK:")
    print("-"*50)
    X = df['job_description'].values
    y = df[label_columns].values
    
    # Recreate the same splits as in notebook
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, 
        stratify=df['num_labels']
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.176, random_state=42,
        stratify=pd.DataFrame(y_temp).sum(axis=1)
    )
    
    # Check for text overlap
    train_texts = set(X_train)
    val_texts = set(X_val)
    test_texts = set(X_test)
    
    train_val_overlap = len(train_texts & val_texts)
    train_test_overlap = len(train_texts & test_texts)
    val_test_overlap = len(val_texts & test_texts)
    
    print(f"Train-Val overlap: {train_val_overlap} texts")
    print(f"Train-Test overlap: {train_test_overlap} texts")
    print(f"Val-Test overlap: {val_test_overlap} texts")
    
    if any([train_val_overlap, train_test_overlap, val_test_overlap]):
        print("⚠️  DATA LEAKAGE DETECTED! Same texts appear in multiple splits!")
    
    # 6. Analyze label distribution shifts
    print("\n6. LABEL DISTRIBUTION ACROSS SPLITS:")
    print("-"*50)
    print("Label        | Train  | Val    | Test   | Drift")
    print("-"*50)
    for i, label in enumerate(label_columns):
        train_pct = y_train[:, i].mean() * 100
        val_pct = y_val[:, i].mean() * 100
        test_pct = y_test[:, i].mean() * 100
        max_drift = max(abs(train_pct - test_pct), abs(val_pct - test_pct))
        
        drift_indicator = "⚠️" if max_drift > 5 else "✓"
        print(f"{label:12} | {train_pct:5.1f}% | {val_pct:5.1f}% | {test_pct:5.1f}% | {max_drift:4.1f}% {drift_indicator}")
    
    # 7. Identify potentially mislabeled samples
    print("\n7. POTENTIAL LABELING ISSUES:")
    print("-"*50)
    
    # Check for suspiciously short texts with labels
    very_short = df[df['text_length'] < 50]
    if len(very_short) > 0:
        labeled_short = very_short[very_short[label_columns].sum(axis=1) > 0]
        if len(labeled_short) > 0:
            print(f"⚠️  {len(labeled_short)} very short texts (<50 chars) have labels")
            print("   Sample:", labeled_short.iloc[0]['job_description'][:50])
    
    # Check class balance in recent vs old data
    if len(df) > 1000:
        print("\n8. NEW vs OLD DATA COMPARISON (last 200 vs rest):")
        print("-"*50)
        old_data = df.iloc[:-200]
        new_data = df.iloc[-200:]
        
        print("Label        | Old     | New    | Difference")
        print("-"*50)
        for label in label_columns:
            old_pct = old_data[label].mean() * 100
            new_pct = new_data[label].mean() * 100
            diff = new_pct - old_pct
            indicator = "⚠️" if abs(diff) > 10 else ""
            print(f"{label:12} | {old_pct:5.1f}% | {new_pct:5.1f}% | {diff:+6.1f}% {indicator}")
        
        # Check multi-label patterns
        old_multi = (old_data[label_columns].sum(axis=1) > 1).mean() * 100
        new_multi = (new_data[label_columns].sum(axis=1) > 1).mean() * 100
        print(f"\nMulti-label: | {old_multi:5.1f}% | {new_multi:5.1f}% | {new_multi-old_multi:+6.1f}%")
    
    print("\n" + "="*70)
    print("KEY FINDINGS:")
    print("="*70)
    
    # Summarize critical issues
    issues = []
    
    if duplicates > 0:
        issues.append(f"- {duplicates} duplicate texts may cause data leakage")
    
    multi_label_pct = (df['num_labels'] > 1).mean() * 100
    if multi_label_pct < 5:
        issues.append(f"- Only {multi_label_pct:.1f}% multi-label samples (model won't learn multi-label patterns)")
    
    if any([train_val_overlap, train_test_overlap, val_test_overlap]):
        issues.append("- Data leakage between splits detected!")
    
    compliance_pct = df['compliance'].mean() * 100
    if compliance_pct < 10:
        issues.append(f"- Compliance label severely imbalanced ({compliance_pct:.1f}%)")
    
    if len(df) > 1000:
        # Check if new data is different
        for label in label_columns:
            old_pct = old_data[label].mean() * 100
            new_pct = new_data[label].mean() * 100
            if abs(new_pct - old_pct) > 10:
                issues.append(f"- {label} distribution shifted in new 200 samples ({old_pct:.1f}% → {new_pct:.1f}%)")
    
    if issues:
        for issue in issues:
            print(issue)
    else:
        print("✓ No critical issues detected")
    
    return df

def analyze_threshold_stability(df, n_splits=5):
    """Check if threshold optimization is stable across different validation sets"""
    print("\n" + "="*70)
    print("THRESHOLD STABILITY ANALYSIS")
    print("="*70)
    
    label_columns = ['foundation', 'compliance', 'applied']
    X = df['job_description'].values
    y = df[label_columns].values
    
    all_thresholds = {label: [] for label in label_columns}
    
    for split in range(n_splits):
        # Create different validation splits
        X_temp, X_val, y_temp, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42 + split,
            stratify=pd.DataFrame(y).sum(axis=1).clip(upper=1)  # Stratify safely
        )
        
        # Simulate finding optimal thresholds (simplified)
        # In reality, you'd use model predictions here
        for i, label in enumerate(label_columns):
            # Simulate threshold based on class balance in validation
            val_positive_rate = y_val[:, i].mean()
            # More imbalanced = lower threshold typically needed
            simulated_threshold = 0.5 - (0.3 * (0.5 - val_positive_rate))
            all_thresholds[label].append(simulated_threshold)
    
    print("\nThreshold variation across different validation splits:")
    print("Label        | Mean   | Std    | Min    | Max    | Range")
    print("-"*60)
    
    for label in label_columns:
        thresholds = all_thresholds[label]
        mean_t = np.mean(thresholds)
        std_t = np.std(thresholds)
        min_t = np.min(thresholds)
        max_t = np.max(thresholds)
        range_t = max_t - min_t
        
        stability = "✓" if std_t < 0.05 else "⚠️"
        print(f"{label:12} | {mean_t:.3f} | {std_t:.3f} | {min_t:.3f} | {max_t:.3f} | {range_t:.3f} {stability}")
    
    print("\n💡 High variation (std > 0.05) indicates unstable threshold optimization")

if __name__ == "__main__":
    print("Running comprehensive diagnostics on your multilabel classification data...\n")
    
    # Analyze the data
    df = analyze_data_issues('job_classification_labels_6_cleaned.csv')
    
    # Check threshold stability
    analyze_threshold_stability(df)
    
    print("\n" + "="*70)
    print("RECOMMENDATIONS:")
    print("="*70)
    print("""
1. ADDRESS DATA ISSUES:
   - Remove or handle duplicate texts
   - Increase multi-label samples (aim for >10% of data)
   - Ensure balanced representation in new labels

2. IMPROVE THRESHOLD OPTIMIZATION:
   - Use k-fold cross-validation for threshold selection
   - Set minimum threshold at 0.25 (never go below)
   - Use separate tune/validate sets

3. VALIDATE NEW LABELS:
   - Check if the 200 new labels have consistent patterns
   - Consider training separate models for old vs new data initially
   - Manually review a sample of new labels for quality

4. DEBUGGING STEPS:
   - Plot confidence score distributions for each label
   - Check if model outputs are properly calibrated
   - Analyze errors specifically on the new 200 labels
""")