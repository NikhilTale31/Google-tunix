"""GRPO algorithm configuration."""

from dataclasses import dataclass
from configs.base_config import BaseConfig


@dataclass
class GRPOConfig(BaseConfig):
    """Configuration for GRPO algorithm."""
    
    # GRPO parameters
    num_generations: int = 2  # G in GRPO paper
    num_iterations: int = 1   # μ in GRPO paper
    beta: float = 0.08        # KL penalty coefficient
    epsilon: float = 0.2      # PPO-style clipping parameter
    
    # Rollout engine
    rollout_engine: str = "vanilla"  # 'vanilla' or other engines
    offload_to_cpu: bool = False
    
    # Reward function weights (optional)
    reward_weights: dict = None
    
    def __post_init__(self):
        """Validate GRPO configuration."""
        super().__post_init__()
        
        if self.num_generations < 2:
            raise ValueError("num_generations must be at least 2 for GRPO")
        if self.num_iterations < 1:
            raise ValueError("num_iterations must be positive")
        if self.beta < 0:
            raise ValueError("beta (KL coefficient) must be non-negative")
        if self.epsilon <= 0 or self.epsilon > 1:
            raise ValueError("epsilon must be in (0, 1]")
