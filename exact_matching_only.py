import pandas as pd
import glob
import re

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

pd.set_option('display.max_columns', None)

# Load master and placebo datasets
df_master = pd.read_csv('Master Dataset_21May2024_series_co_yr.csv')
df_placebo = pd.read_csv('Placebo Startups 2012-end23.csv')

files = glob.glob(".\\data/fortnightly/**/*.gz", recursive=True)

# Preprocess names
df_master.drop_duplicates(subset=['Organization Name'], keep='first', inplace=True)
df_placebo.drop_duplicates(subset=['name_x'], keep='first', inplace=True)
df_master['clean_name'] = df_master['Organization Name'].apply(preprocess_name)
df_placebo['clean_name'] = df_placebo['name_x'].apply(preprocess_name)

# Initialize tracking variables
first_write_master = True
first_write_placebo = True
master_columns = None
placebo_columns = None
mismatched_files_master = []
mismatched_files_placebo = []

tot_files = len(files)
total_matches_master = 0
total_matches_placebo = 0

for indx, file in enumerate(files):
    print(f"Processing files [{indx+1}/{tot_files}] - [Exact Matches Master {total_matches_master}] [Exact Matches Placebo {total_matches_placebo}]".ljust(120), end="\r")
    
    # Read job file
    df_job = pd.read_csv(file)
    df_job['cleaned_company_name'] = df_job['company_name'].apply(preprocess_name)
    df_job["state_name"] = df_job["state_name"].replace({"Washington, D.C. (District of Columbia)": "District of Columbia"})
    
    # Process master dataset - EXACT MATCHING ONLY
    df_matched_exact_master = df_master.merge(
        df_job,
        left_on='clean_name',
        right_on='cleaned_company_name',
        how='inner',  # Only get matches
        suffixes=('', '_job')
    )
    df_matched_exact_master['match_strength'] = 'exact'
    
    # Write master matches to CSV
    if not df_matched_exact_master.empty:
        if first_write_master:
            master_columns = df_matched_exact_master.columns.tolist()
            df_matched_exact_master.to_csv('master_exact_matched_jobs.csv', index=False, mode='w', header=True)
            first_write_master = False
        else:
            current_columns = df_matched_exact_master.columns.tolist()
            if current_columns == master_columns:
                df_matched_exact_master.to_csv('master_exact_matched_jobs.csv', index=False, mode='a', header=False)
            else:
                print(f"\nHeader mismatch for master file: {file}")
                mismatched_files_master.append(file)
        
        total_matches_master += len(df_matched_exact_master)
    
    # Process placebo dataset - EXACT MATCHING ONLY
    df_matched_exact_placebo = df_placebo.merge(
        df_job,
        left_on='clean_name',
        right_on='cleaned_company_name',
        how='inner',  # Only get matches
        suffixes=('', '_job')
    )
    df_matched_exact_placebo['match_strength'] = 'exact'
    
    # Write placebo matches to CSV
    if not df_matched_exact_placebo.empty:
        if first_write_placebo:
            placebo_columns = df_matched_exact_placebo.columns.tolist()
            df_matched_exact_placebo.to_csv('placebo_exact_matched_jobs.csv', index=False, mode='w', header=True)
            first_write_placebo = False
        else:
            current_columns = df_matched_exact_placebo.columns.tolist()
            if current_columns == placebo_columns:
                df_matched_exact_placebo.to_csv('placebo_exact_matched_jobs.csv', index=False, mode='a', header=False)
            else:
                print(f"\nHeader mismatch for placebo file: {file}")
                mismatched_files_placebo.append(file)
        
        total_matches_placebo += len(df_matched_exact_placebo)

print("\nExact matching complete!")
print(f"Total master exact matches: {total_matches_master}")
print(f"Total placebo exact matches: {total_matches_placebo}")
print(f"Master files with mismatched columns: {len(mismatched_files_master)}")
print(f"Placebo files with mismatched columns: {len(mismatched_files_placebo)}")

if mismatched_files_master:
    print("Master mismatched files:", mismatched_files_master[:10])
if mismatched_files_placebo:
    print("Placebo mismatched files:", mismatched_files_placebo[:10])