"""Base configuration class."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class BaseConfig:
    """Base configuration with common settings."""
    
    # Random seed
    seed: int = 42
    
    # Logging
    verbose: bool = True
    log_dir: str = "outputs/logs"
    
    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_interval_steps: int = 50
    max_checkpoints_to_keep: int = 3
    
    # Device settings
    device_type: str = "tpu"  # 'tpu', 'gpu', or 'cpu'
    num_devices: Optional[int] = None  # Auto-detect if None
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.save_interval_steps < 1:
            raise ValueError("save_interval_steps must be positive")
        if self.max_checkpoints_to_keep < 1:
            raise ValueError("max_checkpoints_to_keep must be positive")
