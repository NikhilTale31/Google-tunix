"""Dataset configuration."""

from dataclasses import dataclass
from configs.base_config import BaseConfig


@dataclass
class DatasetConfig(BaseConfig):
    """Configuration for dataset loading and preprocessing."""
    
    # Dataset paths
    dataset_path: str = "/kaggle/input/tunix-multi-domain/data"
    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    
    # Column names (auto-detect if None)
    question_column: str = None
    answer_column: str = None
    
    # Data split
    train_split_ratio: float = 0.9
    val_split_ratio: float = 0.1
    
    # Preprocessing
    extract_answer_from_gsm8k: bool = True
    max_question_length: int = 1024
    max_answer_length: int = 256
    
    # Batching
    shuffle_data: bool = True
    drop_last_batch: bool = False
    
    def __post_init__(self):
        """Validate dataset configuration."""
        super().__post_init__()
        
        if not (0 < self.train_split_ratio < 1):
            raise ValueError("train_split_ratio must be between 0 and 1")
        if not (0 < self.val_split_ratio < 1):
            raise ValueError("val_split_ratio must be between 0 and 1")
        if abs(self.train_split_ratio + self.val_split_ratio - 1.0) > 1e-6:
            raise ValueError("train_split_ratio + val_split_ratio must equal 1.0")
