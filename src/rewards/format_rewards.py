"""Format matching reward functions."""

import re
from typing import List
from src.utils.constants import (
    REASONING_START,
    REASONING_END,
    SOLUTION_START,
    SOLUTION_END,
)


# Regex for exact format matching
match_format_regex = re.compile(
    rf"^[\s]{{0,}}"
    rf"{re.escape(REASONING_START)}.+?{re.escape(REASONING_END)}.*?"
    rf"{re.escape(SOLUTION_START)}(.+?){re.escape(SOLUTION_END)}"
    rf"[\s]{{0,}}$",
    flags=re.MULTILINE | re.DOTALL,
)


def match_format_exactly(prompts: List[str], completions: List[str], **kwargs) -> List[float]:
    """
    Reward for exact format match with reasoning and answer tags.
    
    Args:
        prompts: List of input prompts
        completions: List of model completions
        **kwargs: Additional arguments (ignored)
        
    Returns:
        List of reward scores (3.0 for exact match, 0.0 otherwise)
    """
    return [
        3.0 if match_format_regex.search(response) is not None else 0.0
        for response in completions
    ]


def match_format_approximately(prompts: List[str], completions: List[str], **kwargs) -> List[float]:
    """
    Reward/penalize based on individual tag presence.
    
    Provides graduated feedback:
    - +0.5 for each correctly placed opening/closing tag
    - -0.5 for missing or duplicated tags
    
    Args:
        prompts: List of input prompts
        completions: List of model completions
        **kwargs: Additional arguments (ignored)
        
    Returns:
        List of reward scores (range: -2.0 to +2.0)
    """
    scores = []
    for completion in completions:
        score = 0.0
        # Check each tag (reward if appears exactly once, penalize otherwise)
        score += 0.5 if completion.count(REASONING_START) == 1 else -0.5
        score += 0.5 if completion.count(REASONING_END) == 1 else -0.5
        score += 0.5 if completion.count(SOLUTION_START) == 1 else -0.5
        score += 0.5 if completion.count(SOLUTION_END) == 1 else -0.5
        scores.append(score)
    return scores
