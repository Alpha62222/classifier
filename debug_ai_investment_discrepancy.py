#!/usr/bin/env python3
"""
Debug script to find the exact source of discrepancies between original and memory-efficient versions
"""

import pandas as pd
import numpy as np
import re
from collections import defaultdict

# Load both result sets (you'll need to run both notebooks and save intermediate results)
print("This script will help identify the exact source of discrepancies.")
print("\nTo use this script:")
print("1. Run the original notebook and after calculating flags, save:")
print("   df_master_job.to_pickle('original_results.pkl')")
print("2. Run the memory-efficient notebook and after calculating flags, save:")
print("   df_master_job.to_pickle('efficient_results.pkl')")
print("3. Then run this script\n")

try:
    # Load results from both versions
    df_original = pd.read_pickle('original_results.pkl')
    df_efficient = pd.read_pickle('efficient_results.pkl')
    
    print(f"Original dataset shape: {df_original.shape}")
    print(f"Efficient dataset shape: {df_efficient.shape}")
    
    # Check if the base datasets are the same
    if len(df_original) != len(df_efficient):
        print("\n⚠️  WARNING: Different number of rows in datasets!")
        print(f"   Original: {len(df_original)} rows")
        print(f"   Efficient: {len(df_efficient)} rows")
    
    # Merge on URL to compare job-by-job
    df_compare = df_original[['url', 'Job_AIRelatedness', 'AI_Skilled_Job', 
                             'Job_AIAppliedScore', 'AI_Applied_Job']].merge(
        df_efficient[['url', 'Job_AIRelatedness', 'AI_Skilled_Job', 
                     'Job_AIAppliedScore', 'AI_Applied_Job']], 
        on='url', 
        suffixes=('_orig', '_eff'),
        how='outer',
        indicator=True
    )
    
    # Find jobs that exist in one but not the other
    only_in_original = df_compare[df_compare['_merge'] == 'left_only']
    only_in_efficient = df_compare[df_compare['_merge'] == 'right_only']
    
    if len(only_in_original) > 0:
        print(f"\n⚠️  {len(only_in_original)} jobs only in original dataset")
    if len(only_in_efficient) > 0:
        print(f"\n⚠️  {len(only_in_efficient)} jobs only in efficient dataset")
    
    # Focus on jobs in both datasets
    df_both = df_compare[df_compare['_merge'] == 'both'].copy()
    
    # Find discrepancies in AI_Skilled_Job
    skilled_diff = df_both[df_both['AI_Skilled_Job_orig'] != df_both['AI_Skilled_Job_eff']]
    print(f"\n📊 AI_Skilled_Job discrepancies: {len(skilled_diff)} jobs")
    
    if len(skilled_diff) > 0:
        print("\nExamining AI_Skilled_Job differences:")
        for idx in skilled_diff.index[:5]:  # Show first 5
            row = skilled_diff.loc[idx]
            print(f"\n  URL: {row['url']}")
            print(f"  Original: AIRelatedness={row['Job_AIRelatedness_orig']:.6f}, Flag={row['AI_Skilled_Job_orig']}")
            print(f"  Efficient: AIRelatedness={row['Job_AIRelatedness_eff']:.6f}, Flag={row['AI_Skilled_Job_eff']}")
            print(f"  Score difference: {abs(row['Job_AIRelatedness_orig'] - row['Job_AIRelatedness_eff']):.6f}")
    
    # Find discrepancies in AI_Applied_Job
    applied_diff = df_both[df_both['AI_Applied_Job_orig'] != df_both['AI_Applied_Job_eff']]
    print(f"\n📊 AI_Applied_Job discrepancies: {len(applied_diff)} jobs")
    
    if len(applied_diff) > 0:
        print("\nExamining AI_Applied_Job differences:")
        for idx in applied_diff.index[:5]:  # Show first 5
            row = applied_diff.loc[idx]
            print(f"\n  URL: {row['url']}")
            print(f"  Original: AppliedScore={row['Job_AIAppliedScore_orig']:.6f}, Flag={row['AI_Applied_Job_orig']}")
            print(f"  Efficient: AppliedScore={row['Job_AIAppliedScore_eff']:.6f}, Flag={row['AI_Applied_Job_eff']}")
    
    # Check for score calculation differences
    score_threshold = 0.0001
    score_diffs = df_both[
        (abs(df_both['Job_AIRelatedness_orig'] - df_both['Job_AIRelatedness_eff']) > score_threshold) |
        (abs(df_both['Job_AIAppliedScore_orig'] - df_both['Job_AIAppliedScore_eff']) > score_threshold)
    ]
    
    print(f"\n📊 Jobs with score differences > {score_threshold}: {len(score_diffs)}")
    
    # Analyze score distributions near thresholds
    print("\n🔍 Analyzing scores near thresholds:")
    
    # Near 0.2 threshold for AI_Skilled
    near_skilled = df_both[
        ((df_both['Job_AIRelatedness_orig'] >= 0.19) & (df_both['Job_AIRelatedness_orig'] <= 0.21)) |
        ((df_both['Job_AIRelatedness_eff'] >= 0.19) & (df_both['Job_AIRelatedness_eff'] <= 0.21))
    ]
    print(f"\nJobs with AIRelatedness near 0.2: {len(near_skilled)}")
    
    # Check if any of these have different flags
    near_skilled_diff = near_skilled[near_skilled['AI_Skilled_Job_orig'] != near_skilled['AI_Skilled_Job_eff']]
    print(f"  Of these, {len(near_skilled_diff)} have different AI_Skilled_Job flags")
    
except FileNotFoundError as e:
    print(f"❌ Error: {e}")
    print("\nPlease run both notebooks first and save the results as described above.")
except Exception as e:
    print(f"❌ Unexpected error: {e}")
    import traceback
    traceback.print_exc()