import pandas as pd
import csv
import numpy as np
from datetime import datetime
import math
from nltk import word_tokenize
from nltk.util import ngrams
from collections import Counter
import matplotlib.pyplot as plt
import string
from nltk.corpus import stopwords  # Import stopwords
from nltk.stem import WordNetLemmatizer
# import pyarrow.dataset as ds
import glob
import re
from rapidfuzz import process, fuzz

def preprocess_name(name):
    if pd.isna(name):
        return ""
    name = name.lower()
    name = re.sub(r'[^\w\s]', '', name)  # Remove punctuation
    suffixes = ['inc', 'ltd', 'llc', 'corp', 'co', 'limited', 'corporation']
    pattern = r'\b(?:' + '|'.join(suffixes) + r')\b'
    name = re.sub(pattern, '', name)
    name = re.sub(r'\s+', ' ', name).strip()
    return name

def fast_fuzzy_match(unmatched_df, job_df, source_state_col, threshold=0.7):
    """Batch fuzzy matching using cdist for massive speed improvement"""
    all_matches = []
    
    # Group by state for efficiency
    unique_states = unmatched_df[source_state_col].unique()
    
    for state in unique_states:
        state_unmatched = unmatched_df[unmatched_df[source_state_col] == state]
        state_jobs = job_df[job_df['state_name'] == state]
        
        if len(state_jobs) == 0 or len(state_unmatched) == 0:
            continue
            
        # Get name lists
        unmatched_names = state_unmatched['clean_name'].tolist()
        job_names = state_jobs['cleaned_company_name'].tolist()
        
        # Compute similarity matrix for ALL combinations at once
        # This is 100x faster than row-by-row matching
        scores = process.cdist(
            unmatched_names,
            job_names,
            scorer=fuzz.token_sort_ratio,
            workers=-1  # Use all CPU cores
        )
        
        # Find best matches above threshold
        for i, unmatched_idx in enumerate(state_unmatched.index):
            best_score_idx = np.argmax(scores[i])
            best_score = scores[i][best_score_idx] / 100  # Convert to 0-1
            
            if best_score >= threshold:
                # Get the matching job record
                job_idx = state_jobs.index[best_score_idx]
                
                # Create match record with same column naming as merge
                match_record = state_unmatched.loc[unmatched_idx].copy()
                
                # Add job columns with same suffix pattern as merge operation
                for col in state_jobs.columns:
                    # Only add _job suffix if column already exists in master record
                    if col in match_record.index:
                        match_record[f"{col}_job"] = state_jobs.loc[job_idx, col]
                    else:
                        # Column doesn't exist in master, so add without suffix
                        match_record[col] = state_jobs.loc[job_idx, col]
                
                match_record['match_strength'] = f'fuzzy[{best_score:.3f}]'
                
                all_matches.append(match_record)
    
    return pd.DataFrame(all_matches) if all_matches else pd.DataFrame()

pd.set_option('display.max_columns', None)

# ds_job = ds.dataset("./Data/2020", format="parquet")
# df_job = ds_job.to_table().to_pandas()

df_master=pd.read_csv('Master Dataset_21May2024_series_co_yr.csv')
df_placebo=pd.read_csv('Placebo Startups 2012-end23.csv')


files = glob.glob(".\\data/fortnightly/**/*.gz", recursive=True)

df_master.drop_duplicates(subset=['Organization Name'], keep='first', inplace=True)
df_placebo.drop_duplicates(subset=['name_x'], keep='first', inplace=True)
df_master['clean_name'] = df_master['Organization Name'].apply(preprocess_name)
df_placebo['clean_name'] = df_placebo['name_x'].apply(preprocess_name)

# Initialize flags and column tracking
first_write_master = True
first_write_placebo = True
master_columns = None
placebo_columns = None
mismatched_files_master = []
mismatched_files_placebo = []

tot_files = len(files)
total_matches_master = 0
total_matches_placebo = 0
total_exact_master = 0
total_fuzzy_master = 0
total_exact_placebo = 0
total_fuzzy_placebo = 0

for indx, file in enumerate(files):
    print(f"processing files [{indx+1}/{tot_files}] - [Matches Master {total_matches_master}] [Matches Placebo {total_matches_placebo}]".ljust(120), end="\r")
    df_job = pd.read_csv(file)
    df_job['cleaned_company_name'] = df_job['company_name'].apply(preprocess_name)
    df_job["state_name"] = df_job["state_name"].replace({"Washington, D.C. (District of Columbia)": "District of Columbia"})
    
    # Process master dataset
    # Step 1: Exact matching
    df_exact_master = df_master.merge(
        df_job,
        left_on='clean_name',
        right_on='cleaned_company_name',
        how='inner',  # Only get matches, not all master records
        suffixes=('', '_job')
    )
    df_matched_exact_master = df_exact_master.copy()
    df_matched_exact_master['match_strength'] = 'exact'
    
    # Step 2: Fuzzy matching for unmatched records - OPTIMIZED VERSION
    # Get unmatched records from original master, not from merge result
    exact_matched_clean_names = set(df_matched_exact_master['clean_name'].values)
    df_unmatched_master = df_master[~df_master['clean_name'].isin(exact_matched_clean_names)].copy()
    df_matched_fuzzy_master = fast_fuzzy_match(df_unmatched_master, df_job, 'state', 0.7)
    
    # Combine exact and fuzzy matches
    df_all_matches_master = pd.concat([df_matched_exact_master, df_matched_fuzzy_master], ignore_index=True)
    
    # Write to CSV if there are matches
    if not df_all_matches_master.empty:
        if first_write_master:
            # First write: store columns and write with headers
            master_columns = df_all_matches_master.columns.tolist()
            df_all_matches_master.to_csv('master_matched_jobs.csv', index=False, mode='w', header=True)
            first_write_master = False
        else:
            # Check if columns match
            current_columns = df_all_matches_master.columns.tolist()
            if current_columns == master_columns:
                # Columns match: append without headers
                df_all_matches_master.to_csv('master_matched_jobs.csv', index=False, mode='a', header=False)
            else:
                # Columns don't match: add to mismatched list
                print("Header mismatch for file", file)
                mismatched_files_master.append(file)
        
        total_matches_master += len(df_all_matches_master)
        total_exact_master += len(df_matched_exact_master)
        total_fuzzy_master += len(df_matched_fuzzy_master)
    
    # Process placebo dataset
    # Step 1: Exact matching
    df_exact_placebo = df_placebo.merge(
        df_job,
        left_on='clean_name',
        right_on='cleaned_company_name',
        how='inner',  # Only get matches, not all placebo records
        suffixes=('', '_job')
    )
    df_matched_exact_placebo = df_exact_placebo.copy()
    df_matched_exact_placebo['match_strength'] = 'exact'
    
    # Step 2: Fuzzy matching for unmatched records - OPTIMIZED VERSION
    # Get unmatched records from original placebo, not from merge result
    exact_matched_clean_names = set(df_matched_exact_placebo['clean_name'].values)
    df_unmatched_placebo = df_placebo[~df_placebo['clean_name'].isin(exact_matched_clean_names)].copy()
    df_matched_fuzzy_placebo = fast_fuzzy_match(df_unmatched_placebo, df_job, 'state_code', 0.7)
    
    # Combine exact and fuzzy matches
    df_all_matches_placebo = pd.concat([df_matched_exact_placebo, df_matched_fuzzy_placebo], ignore_index=True)
    
    # Write to CSV if there are matches
    if not df_all_matches_placebo.empty:
        if first_write_placebo:
            # First write: store columns and write with headers
            placebo_columns = df_all_matches_placebo.columns.tolist()
            df_all_matches_placebo.to_csv('placebo_matched_jobs.csv', index=False, mode='w', header=True)
            first_write_placebo = False
        else:
            # Check if columns match
            current_columns = df_all_matches_placebo.columns.tolist()
            if current_columns == placebo_columns:
                # Columns match: append without headers
                df_all_matches_placebo.to_csv('placebo_matched_jobs.csv', index=False, mode='a', header=False)
            else:
                # Columns don't match: add to mismatched list
                print("Header mismatch for file", file)
                mismatched_files_placebo.append(file)
        
        total_matches_placebo += len(df_all_matches_placebo)
        total_exact_placebo += len(df_matched_exact_placebo)
        total_fuzzy_placebo += len(df_matched_fuzzy_placebo)

print("Processing complete!")
print(f"Total master matches written: {total_matches_master} (Exact: {total_exact_master}, Fuzzy: {total_fuzzy_master})")
print(f"Total placebo matches written: {total_matches_placebo} (Exact: {total_exact_placebo}, Fuzzy: {total_fuzzy_placebo})")
print(f"Master files with mismatched columns: {len(mismatched_files_master)}")
print(f"Placebo files with mismatched columns: {len(mismatched_files_placebo)}")

if mismatched_files_master:
    print("Master mismatched files:", mismatched_files_master[:10])  # Show first 10
if mismatched_files_placebo:
    print("Placebo mismatched files:", mismatched_files_placebo[:10])  # Show first 10