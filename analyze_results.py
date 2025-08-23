#!/usr/bin/env python3
"""
Analyze tuning results and create detailed reports
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict
import argparse

def load_results(results_file: str) -> List[Dict]:
    """Load results from JSONL file"""
    results = []
    with open(results_file, 'r') as f:
        for line in f:
            try:
                results.append(json.loads(line))
            except:
                continue
    return results

def create_dataframe(results: List[Dict]) -> pd.DataFrame:
    """Convert results to pandas DataFrame for analysis"""
    rows = []
    for r in results:
        if 'error' in r:
            continue
        
        row = {
            'experiment_id': r['experiment_id'],
            'learning_rate': r['config']['learning_rate'],
            'num_epochs': r['config']['num_epochs'],
            'batch_size': r['config']['batch_size'],
            'warmup_ratio': r['config']['warmup_ratio'],
            'weight_decay': r['config']['weight_decay'],
            'dropout_rate': r['config']['dropout_rate'],
            'foundation_weight': r['config']['foundation_weight'],
            'compliance_weight': r['config']['compliance_weight'],
            'applied_weight': r['config']['applied_weight'],
            'focal_loss_gamma': r['config']['focal_loss_gamma'],
            'label_smoothing': r['config']['label_smoothing'],
            'max_length': r['config']['max_length'],
            'lr_scheduler': r['config']['lr_scheduler_type'],
            'training_time': r.get('training_time', 0),
            
            # Test metrics
            'test_foundation_f1': r['key_metrics']['test_foundation_f1'],
            'test_applied_f1': r['key_metrics']['test_applied_f1'],
            'test_compliance_f1': r['key_metrics']['test_compliance_f1'],
            'test_avg_f1': r['key_metrics']['test_avg_f1'],
            'test_hamming_loss': r['key_metrics']['test_hamming_loss'],
            'test_subset_accuracy': r['key_metrics']['test_subset_accuracy'],
            
            # Target metric (avg of foundation and applied)
            'target_f1': (r['key_metrics']['test_foundation_f1'] + 
                         r['key_metrics']['test_applied_f1']) / 2
        }
        rows.append(row)
    
    return pd.DataFrame(rows)

def analyze_results(df: pd.DataFrame, output_dir: Path):
    """Generate comprehensive analysis and visualizations"""
    
    # Create output directory
    output_dir.mkdir(exist_ok=True)
    
    # 1. Best configurations report
    report_path = output_dir / "detailed_analysis.txt"
    with open(report_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("COMPREHENSIVE HYPERPARAMETER TUNING ANALYSIS\n")
        f.write("="*80 + "\n\n")
        
        # Top 20 by target F1 (foundation + applied average)
        f.write("TOP 20 CONFIGURATIONS BY TARGET F1 (Foundation + Applied Average):\n")
        f.write("-"*80 + "\n")
        top_20 = df.nlargest(20, 'target_f1')
        
        for idx, row in top_20.iterrows():
            f.write(f"\nRank {idx+1}: {row['experiment_id']}\n")
            f.write(f"  Target F1: {row['target_f1']:.4f}\n")
            f.write(f"  Foundation F1: {row['test_foundation_f1']:.4f}\n")
            f.write(f"  Applied F1: {row['test_applied_f1']:.4f}\n")
            f.write(f"  Compliance F1: {row['test_compliance_f1']:.4f}\n")
            f.write(f"  Overall Avg F1: {row['test_avg_f1']:.4f}\n")
            f.write(f"  Hamming Loss: {row['test_hamming_loss']:.4f}\n")
            f.write(f"  Hyperparameters:\n")
            f.write(f"    - Learning Rate: {row['learning_rate']}\n")
            f.write(f"    - Epochs: {row['num_epochs']}\n")
            f.write(f"    - Batch Size: {row['batch_size']}\n")
            f.write(f"    - Warmup Ratio: {row['warmup_ratio']}\n")
            f.write(f"    - Weight Decay: {row['weight_decay']}\n")
            f.write(f"    - Dropout: {row['dropout_rate']}\n")
            f.write(f"    - Class Weights: F={row['foundation_weight']:.2f}, "
                   f"C={row['compliance_weight']:.2f}, A={row['applied_weight']:.2f}\n")
            
            if row['focal_loss_gamma'] > 0:
                f.write(f"    - Focal Loss Gamma: {row['focal_loss_gamma']}\n")
            if row['label_smoothing'] > 0:
                f.write(f"    - Label Smoothing: {row['label_smoothing']}\n")
        
        # Parameter impact analysis
        f.write("\n\n" + "="*80 + "\n")
        f.write("PARAMETER IMPACT ANALYSIS\n")
        f.write("="*80 + "\n\n")
        
        # Correlation with target F1
        numeric_cols = ['learning_rate', 'num_epochs', 'batch_size', 'warmup_ratio',
                       'weight_decay', 'dropout_rate', 'foundation_weight', 
                       'applied_weight', 'focal_loss_gamma', 'label_smoothing']
        
        correlations = df[numeric_cols + ['target_f1']].corr()['target_f1'].drop('target_f1')
        correlations = correlations.sort_values(ascending=False)
        
        f.write("Correlation with Target F1 (Foundation + Applied):\n")
        f.write("-"*40 + "\n")
        for param, corr in correlations.items():
            f.write(f"  {param:20s}: {corr:+.3f}\n")
        
        # Best value for each parameter
        f.write("\n\nBest Average Target F1 by Parameter Value:\n")
        f.write("-"*40 + "\n")
        
        for param in numeric_cols:
            grouped = df.groupby(param)['target_f1'].agg(['mean', 'std', 'count'])
            best_value = grouped['mean'].idxmax()
            best_mean = grouped.loc[best_value, 'mean']
            best_std = grouped.loc[best_value, 'std']
            best_count = grouped.loc[best_value, 'count']
            
            f.write(f"\n{param}:\n")
            f.write(f"  Best value: {best_value}\n")
            f.write(f"  Mean F1: {best_mean:.4f} ± {best_std:.4f} (n={best_count})\n")
            f.write(f"  All values:\n")
            for value, row in grouped.iterrows():
                f.write(f"    {value}: {row['mean']:.4f} ± {row['std']:.4f} (n={row['count']})\n")
    
    print(f"Detailed analysis saved to {report_path}")
    
    # 2. Create visualizations
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    fig.suptitle('Hyperparameter Impact on Target F1 (Foundation + Applied)', fontsize=16)
    
    # Plot impact of each parameter
    params_to_plot = [
        'learning_rate', 'num_epochs', 'batch_size',
        'warmup_ratio', 'weight_decay', 'dropout_rate',
        'foundation_weight', 'applied_weight', 'focal_loss_gamma'
    ]
    
    for idx, param in enumerate(params_to_plot):
        ax = axes[idx // 3, idx % 3]
        
        # Group by parameter value and calculate statistics
        grouped = df.groupby(param)['target_f1'].agg(['mean', 'std', 'count'])
        
        # Plot
        x = grouped.index
        y = grouped['mean']
        yerr = grouped['std']
        
        ax.errorbar(x, y, yerr=yerr, marker='o', capsize=5)
        ax.set_xlabel(param.replace('_', ' ').title())
        ax.set_ylabel('Target F1')
        ax.grid(True, alpha=0.3)
        
        # Rotate x labels if needed
        if len(x) > 5:
            ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'parameter_impact.png', dpi=150)
    print(f"Parameter impact plot saved to {output_dir / 'parameter_impact.png'}")
    
    # 3. Heatmap of top configurations
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Select top 30 configurations
    top_30 = df.nlargest(30, 'target_f1')
    
    # Create heatmap data
    heatmap_params = ['learning_rate', 'num_epochs', 'warmup_ratio', 
                      'weight_decay', 'foundation_weight', 'applied_weight']
    heatmap_data = top_30[heatmap_params].T
    
    # Normalize each row (parameter) to 0-1 scale
    heatmap_normalized = (heatmap_data - heatmap_data.min(axis=1).values.reshape(-1, 1)) / \
                        (heatmap_data.max(axis=1) - heatmap_data.min(axis=1)).values.reshape(-1, 1)
    
    sns.heatmap(heatmap_normalized, cmap='YlOrRd', cbar_kws={'label': 'Normalized Value'})
    ax.set_xlabel('Top 30 Configurations (by Target F1)')
    ax.set_ylabel('Hyperparameters')
    ax.set_title('Hyperparameter Values in Top Configurations')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'top_configs_heatmap.png', dpi=150)
    print(f"Top configurations heatmap saved to {output_dir / 'top_configs_heatmap.png'}")
    
    # 4. F1 scores comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    labels = ['foundation', 'applied', 'compliance']
    for idx, label in enumerate(labels):
        ax = axes[idx]
        col = f'test_{label}_f1'
        
        # Histogram
        ax.hist(df[col], bins=30, edgecolor='black', alpha=0.7)
        ax.axvline(df[col].mean(), color='red', linestyle='--', label=f'Mean: {df[col].mean():.3f}')
        ax.axvline(df[col].max(), color='green', linestyle='--', label=f'Max: {df[col].max():.3f}')
        
        ax.set_xlabel(f'{label.title()} F1 Score')
        ax.set_ylabel('Count')
        ax.set_title(f'{label.title()} F1 Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('F1 Score Distributions Across All Experiments')
    plt.tight_layout()
    plt.savefig(output_dir / 'f1_distributions.png', dpi=150)
    print(f"F1 distributions plot saved to {output_dir / 'f1_distributions.png'}")
    
    # 5. Create CSV with all results
    csv_path = output_dir / 'all_results.csv'
    df.to_csv(csv_path, index=False)
    print(f"All results saved to {csv_path}")
    
    # 6. Summary statistics
    summary_path = output_dir / 'summary_statistics.txt'
    with open(summary_path, 'w') as f:
        f.write("SUMMARY STATISTICS\n")
        f.write("="*50 + "\n\n")
        
        f.write(f"Total experiments: {len(df)}\n\n")
        
        f.write("Target F1 (Foundation + Applied Average):\n")
        f.write(f"  Mean: {df['target_f1'].mean():.4f}\n")
        f.write(f"  Std: {df['target_f1'].std():.4f}\n")
        f.write(f"  Min: {df['target_f1'].min():.4f}\n")
        f.write(f"  Max: {df['target_f1'].max():.4f}\n")
        f.write(f"  Median: {df['target_f1'].median():.4f}\n\n")
        
        for label in ['foundation', 'applied', 'compliance']:
            col = f'test_{label}_f1'
            f.write(f"{label.title()} F1:\n")
            f.write(f"  Mean: {df[col].mean():.4f}\n")
            f.write(f"  Std: {df[col].std():.4f}\n")
            f.write(f"  Min: {df[col].min():.4f}\n")
            f.write(f"  Max: {df[col].max():.4f}\n")
            f.write(f"  Median: {df[col].median():.4f}\n\n")
        
        # Improvement over baseline
        baseline_target = 0.72  # (0.73 + 0.71) / 2 from your current results
        improvements = df[df['target_f1'] > baseline_target]
        f.write(f"Experiments better than baseline ({baseline_target:.2f}): "
               f"{len(improvements)} ({len(improvements)/len(df)*100:.1f}%)\n")
        
        if len(improvements) > 0:
            max_improvement = df['target_f1'].max() - baseline_target
            f.write(f"Max improvement: +{max_improvement:.4f}\n")
    
    print(f"Summary statistics saved to {summary_path}")
    
    return df

def main():
    parser = argparse.ArgumentParser(description='Analyze hyperparameter tuning results')
    parser.add_argument('results_file', type=str,
                       help='Path to JSONL results file')
    parser.add_argument('--output-dir', type=str, default='./analysis_output',
                       help='Directory for saving analysis outputs')
    
    args = parser.parse_args()
    
    # Load results
    print(f"Loading results from {args.results_file}...")
    results = load_results(args.results_file)
    print(f"Loaded {len(results)} experiments")
    
    # Create DataFrame
    df = create_dataframe(results)
    print(f"Successfully parsed {len(df)} experiments")
    
    # Analyze
    output_dir = Path(args.output_dir)
    analyze_results(df, output_dir)
    
    print(f"\nAnalysis complete! Check {output_dir} for outputs.")
    print("\nKey files generated:")
    print(f"  - {output_dir}/detailed_analysis.txt - Comprehensive text report")
    print(f"  - {output_dir}/all_results.csv - All results in CSV format")
    print(f"  - {output_dir}/parameter_impact.png - Parameter impact visualization")
    print(f"  - {output_dir}/top_configs_heatmap.png - Top configurations heatmap")
    print(f"  - {output_dir}/f1_distributions.png - F1 score distributions")

if __name__ == "__main__":
    main()