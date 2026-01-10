"""Training configuration."""

from dataclasses import dataclass
from configs.base_config import BaseConfig


@dataclass
class TrainingConfig(BaseConfig):
    """Configuration for training hyperparameters."""
    
    # Training steps
    batch_size: int = 1
    num_batches: int = 200
    num_epochs: int = 2
    train_fraction: float = 1.0
    
    # Optimizer
    learning_rate: float = 3e-6
    warmup_ratio: float = 0.1
    weight_decay: float = 0.1
    max_grad_norm: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.99
    
    # Generation
    max_prompt_length: int = 256
    max_generation_steps: int = 768
    temperature: float = 0.9
    top_p: float = 1.0
    top_k: int = 50
    
    # Evaluation
    eval_every_n_steps: int = 50
    eval_batch_size: int = 1
    
    # Micro-batching
    train_micro_batch_size: int = 1
    mini_batch_size: int = 1
    
    @property
    def max_steps(self) -> int:
        """Calculate total training steps."""
        return int(self.num_batches * self.train_fraction * self.num_epochs)
    
    @property
    def warmup_steps(self) -> int:
        """Calculate warmup steps."""
        return int(self.max_steps * self.warmup_ratio)
    
    @property
    def kv_cache_size(self) -> int:
        """Calculate KV cache size."""
        return self.max_prompt_length + self.max_generation_steps + 256
