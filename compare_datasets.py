#!/usr/bin/env python3
"""
Compare job_classification_labels_2.csv (better performance) 
with job_classification_labels_4.csv (worse performance)
to identify why more data leads to worse results.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def load_and_analyze_dataset(filepath, name):
    """Load dataset and compute basic statistics"""
    df = pd.read_csv(filepath, dtype={'job_description': str})
    
    # Basic stats
    stats_dict = {
        'name': name,
        'total_samples': len(df),
        'columns': df.columns.tolist()
    }
    
    # Handle NaN job descriptions
    df['job_description'] = df['job_description'].fillna('')
    
    # Text statistics
    df['text_length'] = df['job_description'].str.len()
    stats_dict['text_length_mean'] = df['text_length'].mean()
    stats_dict['text_length_median'] = df['text_length'].median()
    stats_dict['text_length_std'] = df['text_length'].std()
    stats_dict['empty_descriptions'] = (df['text_length'] == 0).sum()
    stats_dict['short_descriptions'] = (df['text_length'] < 100).sum()
    
    # Label statistics
    label_columns = ['foundation', 'compliance', 'applied']
    df['num_labels'] = df[label_columns].sum(axis=1)
    
    for label in label_columns:
        stats_dict[f'{label}_count'] = df[label].sum()
        stats_dict[f'{label}_pct'] = (df[label].sum() / len(df)) * 100
    
    # Multi-label patterns
    stats_dict['no_labels'] = (df['num_labels'] == 0).sum()
    stats_dict['no_labels_pct'] = (stats_dict['no_labels'] / len(df)) * 100
    stats_dict['single_label'] = (df['num_labels'] == 1).sum()
    stats_dict['multi_label'] = (df['num_labels'] > 1).sum()
    
    # Duplicates
    stats_dict['duplicate_texts'] = df['job_description'].duplicated().sum()
    stats_dict['duplicate_rows'] = df.duplicated().sum()
    
    return df, stats_dict

def compare_datasets(df2, stats2, df4, stats4):
    """Compare the two datasets and identify issues"""
    print("="*80)
    print("DATASET COMPARISON: labels_2 (better) vs labels_4 (worse)")
    print("="*80)
    
    # 1. SIZE COMPARISON
    print("\n📊 DATASET SIZE:")
    print(f"  labels_2: {stats2['total_samples']} samples")
    print(f"  labels_4: {stats4['total_samples']} samples")
    print(f"  Difference: {stats4['total_samples'] - stats2['total_samples']} (+{((stats4['total_samples']/stats2['total_samples'])-1)*100:.1f}%)")
    
    # 2. UNLABELED DATA - CRITICAL ISSUE
    print("\n🚨 UNLABELED DATA (NO LABELS):")
    print(f"  labels_2: {stats2['no_labels']} ({stats2['no_labels_pct']:.1f}%)")
    print(f"  labels_4: {stats4['no_labels']} ({stats4['no_labels_pct']:.1f}%)")
    
    if stats4['no_labels_pct'] > stats2['no_labels_pct'] + 5:
        print(f"  ⚠️ CRITICAL: labels_4 has {stats4['no_labels_pct']-stats2['no_labels_pct']:.1f}% MORE unlabeled data!")
        print("     This is likely the main cause of performance degradation!")
    
    # 3. LABEL DISTRIBUTION
    print("\n📈 LABEL DISTRIBUTION:")
    print(f"{'Label':<15} {'labels_2 (count/%)':<20} {'labels_4 (count/%)':<20} {'Change'}")
    print("-"*70)
    
    for label in ['foundation', 'compliance', 'applied']:
        count2 = stats2[f'{label}_count']
        pct2 = stats2[f'{label}_pct']
        count4 = stats4[f'{label}_count']
        pct4 = stats4[f'{label}_pct']
        change = pct4 - pct2
        
        status = "⚠️" if abs(change) > 5 else ""
        print(f"{label:<15} {count2:>4} ({pct2:>5.1f}%) {count4:>13} ({pct4:>5.1f}%) {change:>+8.1f}% {status}")
    
    # 4. TEXT QUALITY
    print("\n📝 TEXT QUALITY:")
    print(f"{'Metric':<25} {'labels_2':<15} {'labels_4':<15} {'Difference'}")
    print("-"*60)
    print(f"{'Mean length':<25} {stats2['text_length_mean']:>14.0f} {stats4['text_length_mean']:>14.0f} {stats4['text_length_mean']-stats2['text_length_mean']:>+14.0f}")
    print(f"{'Median length':<25} {stats2['text_length_median']:>14.0f} {stats4['text_length_median']:>14.0f} {stats4['text_length_median']-stats2['text_length_median']:>+14.0f}")
    print(f"{'Empty descriptions':<25} {stats2['empty_descriptions']:>14} {stats4['empty_descriptions']:>14} {stats4['empty_descriptions']-stats2['empty_descriptions']:>+14}")
    print(f"{'Short (<100 chars)':<25} {stats2['short_descriptions']:>14} {stats4['short_descriptions']:>14} {stats4['short_descriptions']-stats2['short_descriptions']:>+14}")
    print(f"{'Duplicate texts':<25} {stats2['duplicate_texts']:>14} {stats4['duplicate_texts']:>14} {stats4['duplicate_texts']-stats2['duplicate_texts']:>+14}")
    
    # 5. MULTI-LABEL PATTERNS
    print("\n🏷️ LABELING PATTERNS:")
    print(f"{'Pattern':<25} {'labels_2':<15} {'labels_4':<15}")
    print("-"*55)
    print(f"{'No labels (0)':<25} {stats2['no_labels']:>14} {stats4['no_labels']:>14}")
    print(f"{'Single label (1)':<25} {stats2['single_label']:>14} {stats4['single_label']:>14}")
    print(f"{'Multi-label (>1)':<25} {stats2['multi_label']:>14} {stats4['multi_label']:>14}")

def analyze_new_samples(df2, df4):
    """Analyze the quality of newly added samples in labels_4"""
    print("\n" + "="*80)
    print("NEW SAMPLES ANALYSIS (samples in labels_4 but not in labels_2)")
    print("="*80)
    
    # Find new samples (assuming job_description is unique identifier)
    # Use a more robust comparison
    df2_texts = set(df2['job_description'].fillna('').str.strip())
    df4['is_new'] = ~df4['job_description'].fillna('').str.strip().isin(df2_texts)
    
    new_samples = df4[df4['is_new']]
    old_samples = df4[~df4['is_new']]
    
    print(f"\n📊 Sample Distribution:")
    print(f"  Old samples (from labels_2): {len(old_samples)}")
    print(f"  New samples (added in labels_4): {len(new_samples)}")
    
    if len(new_samples) > 0:
        # Compare label quality
        label_columns = ['foundation', 'compliance', 'applied']
        new_samples['num_labels'] = new_samples[label_columns].sum(axis=1)
        old_samples['num_labels'] = old_samples[label_columns].sum(axis=1)
        
        new_unlabeled = (new_samples['num_labels'] == 0).sum()
        old_unlabeled = (old_samples['num_labels'] == 0).sum()
        
        new_unlabeled_pct = (new_unlabeled / len(new_samples)) * 100 if len(new_samples) > 0 else 0
        old_unlabeled_pct = (old_unlabeled / len(old_samples)) * 100 if len(old_samples) > 0 else 0
        
        print(f"\n🚨 UNLABELED DATA COMPARISON:")
        print(f"  Old samples: {old_unlabeled}/{len(old_samples)} ({old_unlabeled_pct:.1f}%) unlabeled")
        print(f"  New samples: {new_unlabeled}/{len(new_samples)} ({new_unlabeled_pct:.1f}%) unlabeled")
        
        if new_unlabeled_pct > old_unlabeled_pct + 10:
            print(f"\n  ⚠️ CRITICAL FINDING: New samples have {new_unlabeled_pct:.1f}% unlabeled rate!")
            print("     The newly added data has poor labeling quality!")
            print("     This explains the performance degradation.")
        
        # Compare text quality
        new_text_length = new_samples['job_description'].fillna('').str.len().mean()
        old_text_length = old_samples['job_description'].fillna('').str.len().mean()
        
        print(f"\n📝 TEXT QUALITY COMPARISON:")
        print(f"  Old samples: avg length = {old_text_length:.0f} chars")
        print(f"  New samples: avg length = {new_text_length:.0f} chars")
        
        if new_text_length < old_text_length * 0.7:
            print(f"  ⚠️ New samples are {100*(1-new_text_length/old_text_length):.0f}% shorter!")
        
        # Show examples of problematic new samples
        problematic = new_samples[new_samples['num_labels'] == 0].head(5)
        if len(problematic) > 0:
            print(f"\n📋 Examples of problematic NEW unlabeled samples:")
            for idx, row in problematic.iterrows():
                text = row['job_description'][:100] if pd.notna(row['job_description']) else "[EMPTY]"
                print(f"  - {text}...")
    
    return new_samples, old_samples

def check_label_consistency(df2, df4):
    """Check if same job descriptions have different labels"""
    print("\n" + "="*80)
    print("LABEL CONSISTENCY CHECK")
    print("="*80)
    
    # Find common job descriptions
    df2_copy = df2.copy()
    df4_copy = df4.copy()
    
    df2_copy['job_description_clean'] = df2_copy['job_description'].fillna('').str.strip()
    df4_copy['job_description_clean'] = df4_copy['job_description'].fillna('').str.strip()
    
    # Merge on job description
    merged = pd.merge(
        df2_copy[['job_description_clean', 'foundation', 'compliance', 'applied']],
        df4_copy[['job_description_clean', 'foundation', 'compliance', 'applied']],
        on='job_description_clean',
        suffixes=('_v2', '_v4'),
        how='inner'
    )
    
    if len(merged) > 0:
        # Check for label changes
        label_changes = 0
        for label in ['foundation', 'compliance', 'applied']:
            changes = (merged[f'{label}_v2'] != merged[f'{label}_v4']).sum()
            if changes > 0:
                label_changes += changes
                print(f"  {label}: {changes} samples have different labels between datasets")
        
        if label_changes > 0:
            print(f"\n  ⚠️ CRITICAL: {label_changes} label inconsistencies found!")
            print("     Same job descriptions have different labels in the two datasets!")
            print("     This causes the model to learn contradictory patterns.")
            
            # Show examples
            print("\n  Examples of inconsistent labeling:")
            for label in ['foundation', 'compliance', 'applied']:
                inconsistent = merged[merged[f'{label}_v2'] != merged[f'{label}_v4']].head(2)
                if len(inconsistent) > 0:
                    print(f"\n  {label.upper()} inconsistencies:")
                    for _, row in inconsistent.iterrows():
                        print(f"    Text: {row['job_description_clean'][:80]}...")
                        print(f"    labels_2: {label}={row[f'{label}_v2']}, labels_4: {label}={row[f'{label}_v4']}")

def generate_visualizations(df2, df4, stats2, stats4):
    """Create comparison visualizations"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 1. Dataset size comparison
    ax = axes[0, 0]
    datasets = ['labels_2\n(better)', 'labels_4\n(worse)']
    sizes = [stats2['total_samples'], stats4['total_samples']]
    colors = ['green', 'red']
    ax.bar(datasets, sizes, color=colors, alpha=0.7)
    ax.set_title('Dataset Size')
    ax.set_ylabel('Number of Samples')
    for i, v in enumerate(sizes):
        ax.text(i, v + 10, str(v), ha='center')
    
    # 2. Unlabeled data comparison
    ax = axes[0, 1]
    unlabeled = [stats2['no_labels_pct'], stats4['no_labels_pct']]
    ax.bar(datasets, unlabeled, color=['green', 'red'], alpha=0.7)
    ax.set_title('Unlabeled Data (%)')
    ax.set_ylabel('Percentage')
    ax.axhline(y=20, color='orange', linestyle='--', label='Warning threshold')
    for i, v in enumerate(unlabeled):
        ax.text(i, v + 1, f'{v:.1f}%', ha='center')
    ax.legend()
    
    # 3. Label distribution
    ax = axes[0, 2]
    labels = ['foundation', 'compliance', 'applied']
    x = np.arange(len(labels))
    width = 0.35
    
    counts2 = [stats2[f'{l}_pct'] for l in labels]
    counts4 = [stats4[f'{l}_pct'] for l in labels]
    
    ax.bar(x - width/2, counts2, width, label='labels_2', color='green', alpha=0.7)
    ax.bar(x + width/2, counts4, width, label='labels_4', color='red', alpha=0.7)
    ax.set_xlabel('Labels')
    ax.set_ylabel('Percentage')
    ax.set_title('Label Distribution')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    
    # 4. Text length distribution
    ax = axes[1, 0]
    df2['text_length'] = df2['job_description'].fillna('').str.len()
    df4['text_length'] = df4['job_description'].fillna('').str.len()
    
    ax.hist([df2['text_length'], df4['text_length']], bins=30, label=['labels_2', 'labels_4'], 
            color=['green', 'red'], alpha=0.5)
    ax.set_xlabel('Text Length (characters)')
    ax.set_ylabel('Frequency')
    ax.set_title('Text Length Distribution')
    ax.legend()
    ax.set_xlim(0, 5000)
    
    # 5. Multi-label patterns
    ax = axes[1, 1]
    patterns = ['No labels\n(0)', 'Single\n(1)', 'Multi\n(>1)']
    pattern_data2 = [stats2['no_labels'], stats2['single_label'], stats2['multi_label']]
    pattern_data4 = [stats4['no_labels'], stats4['single_label'], stats4['multi_label']]
    
    x = np.arange(len(patterns))
    ax.bar(x - width/2, pattern_data2, width, label='labels_2', color='green', alpha=0.7)
    ax.bar(x + width/2, pattern_data4, width, label='labels_4', color='red', alpha=0.7)
    ax.set_xlabel('Label Pattern')
    ax.set_ylabel('Count')
    ax.set_title('Labeling Patterns')
    ax.set_xticks(x)
    ax.set_xticklabels(patterns)
    ax.legend()
    
    # 6. Class imbalance ratio
    ax = axes[1, 2]
    label_columns = ['foundation', 'compliance', 'applied']
    
    # Calculate imbalance for each dataset
    min2 = min(stats2[f'{l}_count'] for l in label_columns if stats2[f'{l}_count'] > 0)
    max2 = max(stats2[f'{l}_count'] for l in label_columns)
    ratio2 = max2/min2 if min2 > 0 else float('inf')
    
    min4 = min(stats4[f'{l}_count'] for l in label_columns if stats4[f'{l}_count'] > 0)
    max4 = max(stats4[f'{l}_count'] for l in label_columns)
    ratio4 = max4/min4 if min4 > 0 else float('inf')
    
    ax.bar(datasets, [ratio2, ratio4], color=['green', 'red'], alpha=0.7)
    ax.set_title('Class Imbalance Ratio')
    ax.set_ylabel('Max/Min Class Ratio')
    ax.axhline(y=3, color='orange', linestyle='--', label='High imbalance')
    for i, v in enumerate([ratio2, ratio4]):
        ax.text(i, v + 0.1, f'{v:.1f}:1', ha='center')
    ax.legend()
    
    plt.suptitle('Dataset Comparison: labels_2 (better F1~0.8) vs labels_4 (worse performance)', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('dataset_comparison.png', dpi=150, bbox_inches='tight')
    print("\n📊 Visualization saved to: dataset_comparison.png")

def main():
    print("\n" + "="*80)
    print(" DATASET COMPARISON ANALYSIS")
    print(" Why does labels_2 perform better than labels_4?")
    print("="*80)
    
    # Load both datasets
    print("\n📂 Loading datasets...")
    df2, stats2 = load_and_analyze_dataset('job_classification_labels_2.csv', 'labels_2')
    df4, stats4 = load_and_analyze_dataset('job_classification_labels_4.csv', 'labels_4')
    
    # Run comparisons
    compare_datasets(df2, stats2, df4, stats4)
    new_samples, old_samples = analyze_new_samples(df2, df4)
    check_label_consistency(df2, df4)
    
    # Generate visualizations
    generate_visualizations(df2, df4, stats2, stats4)
    
    # Final diagnosis
    print("\n" + "="*80)
    print("🔍 ROOT CAUSE ANALYSIS")
    print("="*80)
    
    print("\n🎯 WHY LABELS_4 PERFORMS WORSE:")
    
    reasons = []
    
    if stats4['no_labels_pct'] > stats2['no_labels_pct'] + 5:
        reasons.append(f"1. High unlabeled data: {stats4['no_labels_pct']:.1f}% vs {stats2['no_labels_pct']:.1f}% in labels_2")
    
    if len(new_samples) > 0:
        new_unlabeled_pct = (new_samples['num_labels'] == 0).sum() / len(new_samples) * 100
        if new_unlabeled_pct > 30:
            reasons.append(f"2. Poor quality new data: {new_unlabeled_pct:.1f}% of new samples are unlabeled")
    
    if stats4['duplicate_texts'] > stats2['duplicate_texts']:
        reasons.append(f"3. More duplicates: {stats4['duplicate_texts']} vs {stats2['duplicate_texts']}")
    
    compliance_ratio = stats4['compliance_pct'] / stats2['compliance_pct'] if stats2['compliance_pct'] > 0 else 0
    if compliance_ratio < 0.7:
        reasons.append(f"4. Reduced minority class: Compliance dropped from {stats2['compliance_pct']:.1f}% to {stats4['compliance_pct']:.1f}%")
    
    for i, reason in enumerate(reasons, 1):
        print(f"   {reason}")
    
    print("\n✅ RECOMMENDED FIXES:")
    print("   1. Remove unlabeled samples: df = df[df[label_columns].sum(axis=1) > 0]")
    print("   2. Review and fix labeling for new samples")
    print("   3. Remove duplicates: df = df.drop_duplicates(subset=['job_description'])")
    print("   4. Ensure consistent labeling criteria across datasets")
    print("   5. Consider using only high-quality labeled data from labels_2")
    
    # Create cleaned version
    print("\n📁 Creating cleaned dataset...")
    label_columns = ['foundation', 'compliance', 'applied']
    df4_cleaned = df4[df4[label_columns].sum(axis=1) > 0].copy()
    df4_cleaned = df4_cleaned.drop_duplicates(subset=['job_description'])
    df4_cleaned.to_csv('job_classification_labels_4_cleaned.csv', index=False)
    
    print(f"✅ Saved cleaned dataset: job_classification_labels_4_cleaned.csv")
    print(f"   Original: {len(df4)} samples")
    print(f"   Cleaned: {len(df4_cleaned)} samples")
    print(f"   Removed: {len(df4) - len(df4_cleaned)} problematic samples")
    
    return stats2, stats4

if __name__ == "__main__":
    stats2, stats4 = main()
    print("\n" + "="*80)
    print("Analysis complete! Check the findings above.")
    print("="*80)