"""Model configuration for Gemma models."""

from dataclasses import dataclass
from configs.base_config import BaseConfig


@dataclass
class ModelConfig(BaseConfig):
    """Configuration for Gemma model loading and adaptation."""
    
    # Model identification
    model_name: str = "gemma2-2b-it"
    model_version: str = "2-2b-it"  # Tunix version string
    model_source: str = "kaggle"  # 'kaggle', 'huggingface', or 'local'
    
    # Paths
    model_checkpoint_path: str = "/kaggle/input/gemma-2/flax"
    tokenizer_path: str = "/kaggle/input/gemma-2/flax/gemma2-2b-it/tokenizer.model"
    intermediate_ckpt_dir: str = "/kaggle/working/intermediate_ckpt"
    
    # LoRA configuration
    use_lora: bool = True
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_module_path: str = ".*attention"  # Regex for target modules
    
    # Mesh configuration
    mesh_shape: tuple = None  # Auto-detect if None
    mesh_names: tuple = ("fsdp", "tp")
    
    # Model display
    model_display: bool = False
