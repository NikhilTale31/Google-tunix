"""Constants used throughout the project."""

# Format tags for reasoning traces
REASONING_START = "<reasoning>"
REASONING_END = "</reasoning>"
SOLUTION_START = "<answer>"
SOLUTION_END = "</answer>"

# System prompt template
SYSTEM_PROMPT = f"""You are given a problem. Think about the problem and \
provide your reasoning. Place it between {REASONING_START} and \
{REASONING_END}. Then, provide the final answer (i.e., just one numerical \
value or short text) between {SOLUTION_START} and {SOLUTION_END}."""

# Default seeds
DEFAULT_SEED = 42

# Model defaults
DEFAULT_MODEL_VERSION = "gemma2-2b-it"
DEFAULT_TUNIX_VERSION = "2-2b-it"
