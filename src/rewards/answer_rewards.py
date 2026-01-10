"""Answer correctness reward functions."""

import re
from typing import List
from src.utils.constants import SOLUTION_START, SOLUTION_END, REASONING_START, REASONING_END


# Regex for extracting answers
match_format_regex = re.compile(
    rf"^[\s]{{0,}}"
    rf"{re.escape(REASONING_START)}.+?{re.escape(REASONING_END)}.*?"
    rf"{re.escape(SOLUTION_START)}(.+?){re.escape(SOLUTION_END)}"
    rf"[\s]{{0,}}$",
    flags=re.MULTILINE | re.DOTALL,
)

match_numbers_regex = re.compile(
    rf"{re.escape(SOLUTION_START)}.*?([\d\.]+)",
    flags=re.MULTILINE | re.DOTALL
)


def check_answer(prompts: List[str], completions: List[str], answer: List[str], **kwargs) -> List[float]:
    """
    Reward based on answer correctness.
    
    Scoring:
    - Exact string match: 3.0 points
    - Exact numeric match (within 1e-6): 3.0 points
    - Close approximation (within 10%): 0.5 points
    - Somewhat close (within 20%): 0.25 points
    - Incorrect: -1.0 points
    - Cannot parse: -0.5 points
    
    Args:
        prompts: List of input prompts
        completions: List of model completions
        answer: List of ground truth answers
        **kwargs: Additional arguments (ignored)
        
    Returns:
        List of reward scores
    """
    scores = []
    
    # Extract answers from completions
    extracted = [
        m.group(1) if (m := match_format_regex.search(r)) else None
        for r in completions
    ]
    
    for guess, true_answer in zip(extracted, answer):
        score = 0.0
        
        if guess is None:
            scores.append(0.0)
            continue
        
        # Exact string match
        if guess.strip() == str(true_answer).strip():
            score += 3.0
        else:
            # Try numeric comparison
            try:
                guess_num = float(guess.strip().replace(',', ''))
                true_num = float(str(true_answer).strip().replace(',', ''))
                
                if abs(guess_num - true_num) < 1e-6:
                    score += 3.0  # Exact numeric match
                else:
                    ratio = guess_num / true_num if true_num != 0 else 0
                    if 0.9 <= ratio <= 1.1:
                        score += 0.5  # Close (within 10%)
                    elif 0.8 <= ratio <= 1.2:
                        score += 0.25  # Somewhat close (within 20%)
                    else:
                        score -= 1.0  # Wrong
            except (ValueError, ZeroDivisionError):
                score -= 0.5  # Can't parse
        
        scores.append(score)
    
    return scores


def check_numbers(prompts: List[str], completions: List[str], answer: List[str], **kwargs) -> List[float]:
    """
    Extract and compare numbers from answer tags.
    
    Secondary verification extracting numerical values for mathematical problems.
    
    Args:
        prompts: List of input prompts
        completions: List of model completions
        answer: List of ground truth answers
        **kwargs: Additional arguments (ignored)
        
    Returns:
        List of reward scores (1.5 for exact match, 0.0 otherwise)
    """
    scores = []
    
    # Extract last number from answer tags
    extracted = [
        m.group(1) if (m := match_numbers_regex.search(r)) else None
        for r in completions
    ]
    
    for guess, true_answer in zip(extracted, answer):
        if guess is None:
            scores.append(0.0)
            continue
        
        try:
            guess_num = float(guess.strip())
            true_num = float(str(true_answer).strip().replace(',', ''))
            scores.append(1.5 if abs(guess_num - true_num) < 1e-6 else 0.0)
        except (ValueError, ZeroDivisionError):
            scores.append(0.0)
    
    return scores
