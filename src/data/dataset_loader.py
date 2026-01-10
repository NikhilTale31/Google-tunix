"""Dataset loading utilities."""

import os
from typing import List, Optional
import pandas as pd


def load_dataset_from_csv(
    dataset_path: str,
    file_pattern: str = "*.csv"
) -> pd.DataFrame:
    """
    Load dataset from CSV files in the specified directory.
    
    Args:
        dataset_path: Path to directory containing CSV files
        file_pattern: Pattern to match CSV files (default: "*.csv")
        
    Returns:
        Combined pandas DataFrame from all CSV files
        
    Raises:
        FileNotFoundError: If no CSV files found in the directory
    """
    csv_files = []
    
    # Walk through directory to find CSV files
    for root, dirs, files in os.walk(dataset_path):
        for f in files:
            if f.endswith('.csv'):
                csv_files.append(os.path.join(root, f))
    
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {dataset_path}")
    
    print(f"Found {len(csv_files)} CSV file(s):")
    for csv_file in csv_files:
        print(f"  - {csv_file}")
    
    # Load and concatenate all CSVs
    dfs = []
    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        print(f"    Loaded {len(df)} rows")
        dfs.append(df)
    
    combined_df = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal rows: {len(combined_df)}")
    print(f"Columns: {list(combined_df.columns)}")
    
    return combined_df


def detect_column_names(df: pd.DataFrame) -> tuple:
    """
    Auto-detect question and answer column names.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Tuple of (question_column, answer_column)
        
    Raises:
        ValueError: If columns cannot be detected
    """
    question_candidates = ['question', 'problem', 'prompt', 'input', 'text', 'query']
    answer_candidates = ['answer', 'solution', 'output', 'target', 'response']
    
    question_col = None
    answer_col = None
    
    for col in question_candidates:
        if col in df.columns:
            question_col = col
            break
    
    for col in answer_candidates:
        if col in df.columns:
            answer_col = col
            break
    
    if question_col is None or answer_col is None:
        raise ValueError(
            f"Could not detect question/answer columns. "
            f"Available columns: {list(df.columns)}"
        )
    
    return question_col, answer_col
