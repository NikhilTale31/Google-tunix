"""Data preprocessing utilities."""

from typing import List, Tuple
import pandas as pd
import numpy as np
from src.utils.prompts import extract_answer, format_prompt
from src.utils.constants import SYSTEM_PROMPT


def preprocess_dataset(
    df: pd.DataFrame,
    question_col: str,
    answer_col: str,
    system_prompt: str = SYSTEM_PROMPT,
    seed: int = 42,
    train_split: float = 0.9
) -> Tuple[List[dict], List[dict]]:
    """
    Preprocess dataset for training.
    
    Args:
        df: Input DataFrame
        question_col: Name of question column
        answer_col: Name of answer column
        system_prompt: System prompt to use
        seed: Random seed for splitting
        train_split: Fraction of data for training
        
    Returns:
        Tuple of (train_samples, val_samples)
    """
    # Prepare prompts and answers
    prompts_list = []
    answers_list = []
    questions_list = []
    
    for _, row in df.iterrows():
        question = str(row[question_col])
        answer = extract_answer(row[answer_col])
        prompt = format_prompt(question, system_prompt)
        
        prompts_list.append(prompt)
        answers_list.append(answer)
        questions_list.append(question)
    
    print(f"Prepared {len(prompts_list)} examples")
    
    # Split into train/val
    np.random.seed(seed)
    indices = np.random.permutation(len(prompts_list))
    split_idx = int(len(indices) * train_split)
    
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    # Create sample dictionaries
    train_samples = []
    val_samples = []
    
    for i in train_indices:
        train_samples.append({
            'prompts': prompts_list[i],
            'answer': answers_list[i],
            'question': questions_list[i],
        })
    
    for i in val_indices:
        val_samples.append({
            'prompts': prompts_list[i],
            'answer': answers_list[i],
            'question': questions_list[i],
        })
    
    print(f"Train samples: {len(train_samples)}")
    print(f"Val samples: {len(val_samples)}")
    
    return train_samples, val_samples
