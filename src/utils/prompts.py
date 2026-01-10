"""Prompt formatting utilities."""

from src.utils.constants import SYSTEM_PROMPT


def extract_answer(text: str) -> str:
    """
    Extract answer from GSM8K format (solution #### answer).
    
    Args:
        text: Raw answer text possibly containing #### separator
        
    Returns:
        Extracted answer string
    """
    if "####" in str(text):
        return str(text).split("####")[-1].strip()
    return str(text).strip()


def format_prompt(question: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    """
    Format prompt with Gemma chat template.
    
    Args:
        question: The question to ask the model
        system_prompt: System instructions for the model
        
    Returns:
        Formatted prompt string
    """
    return f"""<start_of_turn>user
{system_prompt}

Question: {question}<end_of_turn>
<start_of_turn>model
"""
