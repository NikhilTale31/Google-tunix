"""Grain dataset utilities for TPU optimization."""

from typing import List
try:
    from grain._src.python.dataset.dataset import MapDataset
    from grain._src.python.dataset.base import RandomAccessDataSource
    GRAIN_AVAILABLE = True
except ImportError:
    GRAIN_AVAILABLE = False
    MapDataset = None
    RandomAccessDataSource = None


class MyDataSource:
    """Grain data source wrapper for samples."""
    
    def __init__(self, data: List[dict]):
        """
        Initialize data source.
        
        Args:
            data: List of sample dictionaries
        """
        if not GRAIN_AVAILABLE:
            raise ImportError("Grain is not available. Install with: pip install grain-python")
        
        self._data = data
    
    def __getitem__(self, idx: int) -> dict:
        """Get item at index."""
        return self._data[idx]
    
    def __len__(self) -> int:
        """Get dataset length."""
        return len(self._data)


def create_grain_dataset(
    samples: List[dict],
    batch_size: int,
    max_samples: int = None
):
    """
    Create Grain dataset with proper batching for GRPO.
    
    Args:
        samples: List of sample dictionaries
        batch_size: Batch size for training
        max_samples: Maximum number of samples to use (None for all)
        
    Returns:
        Grain MapDataset with batched samples
    """
    if not GRAIN_AVAILABLE:
        raise ImportError("Grain is not available. Install with: pip install grain-python")
    
    # Limit samples if specified
    if max_samples is not None:
        # Ensure divisible by batch_size
        max_samples = (max_samples // batch_size) * batch_size
        max_samples = max(max_samples, batch_size)
        samples = samples[:max_samples]
    
    # Create Grain dataset with batching
    dataset = (
        MapDataset.source(MyDataSource(samples))
        .batch(batch_size)
        .map(lambda batch: {
            'prompts': batch['prompts'],
            'answer': batch['answer'],
            'question': batch['question']
        })
    )
    
    print(f"Created Grain dataset: {len(samples)} samples ({len(samples) // batch_size} batches)")
    
    return dataset
