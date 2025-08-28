#!/usr/bin/env python3
"""
Filter CSV dataset to only include rows where job_description is <= 512 tokens
when tokenized with RoBERTa tokenizer.
"""

import pandas as pd
import argparse
from transformers import AutoTokenizer
from pathlib import Path
from tqdm import tqdm

def count_tokens(text, tokenizer):
    """Count the number of tokens in a text string."""
    if pd.isna(text) or text == '':
        return 0
    
    # Tokenize without truncation to get actual length
    tokens = tokenizer(
        str(text),
        truncation=False,
        padding=False,
        return_attention_mask=False,
        add_special_tokens=True  # Include [CLS] and [SEP] tokens
    )
    
    return len(tokens['input_ids'])

def filter_dataset(csv_path, max_tokens=512):
    """Filter dataset to only include rows with <= max_tokens."""
    
    # Load the tokenizer
    print(f"Loading RoBERTa tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained('roberta-base')
    
    # Fix for RoBERTa padding token (as in your notebook)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # Read CSV
    print(f"Reading CSV from {csv_path}...")
    df = pd.read_csv(csv_path, dtype={'job_description': str})
    original_count = len(df)
    print(f"Original dataset: {original_count} rows")
    
    # Count tokens for each job description
    print("Counting tokens for each job description...")
    tqdm.pandas(desc="Tokenizing")
    df['token_count'] = df['job_description'].progress_apply(
        lambda x: count_tokens(x, tokenizer)
    )
    
    # Filter rows
    df_filtered = df[df['token_count'] <= max_tokens].copy()
    
    # Remove the temporary token_count column
    df_filtered = df_filtered.drop(columns=['token_count'])
    
    # Statistics
    filtered_count = len(df_filtered)
    removed_count = original_count - filtered_count
    
    print(f"\nFiltering Results:")
    print(f"  Original rows: {original_count}")
    print(f"  Kept rows (≤{max_tokens} tokens): {filtered_count}")
    print(f"  Removed rows (>{max_tokens} tokens): {removed_count}")
    print(f"  Retention rate: {filtered_count/original_count*100:.1f}%")
    
    # Analyze label distribution before and after
    if all(col in df.columns for col in ['foundation', 'compliance', 'applied']):
        print("\nLabel distribution comparison:")
        print("-" * 50)
        for label in ['foundation', 'compliance', 'applied']:
            orig_pct = (df[label].sum() / len(df)) * 100
            filt_pct = (df_filtered[label].sum() / len(df_filtered)) * 100 if len(df_filtered) > 0 else 0
            print(f"{label:12} - Before: {orig_pct:5.1f}%, After: {filt_pct:5.1f}%")
    
    return df_filtered

def main():
    parser = argparse.ArgumentParser(
        description='Filter CSV dataset by RoBERTa token length'
    )
    parser.add_argument(
        'input_csv',
        type=str,
        help='Path to input CSV file'
    )
    parser.add_argument(
        '--max-tokens',
        type=int,
        default=512,
        help='Maximum number of tokens (default: 512)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output CSV path (default: {input}_truncated.csv)'
    )
    
    args = parser.parse_args()
    
    # Determine output path
    input_path = Path(args.input_csv)
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.parent / f"{input_path.stem}_truncated.csv"
    
    # Filter dataset
    df_filtered = filter_dataset(args.input_csv, args.max_tokens)
    
    # Save filtered dataset
    print(f"\nSaving filtered dataset to: {output_path}")
    df_filtered.to_csv(output_path, index=False)
    print(f"✅ Done! Filtered dataset saved to: {output_path}")

if __name__ == "__main__":
    main()