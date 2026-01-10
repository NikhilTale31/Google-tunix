# Training Gemma to Reason: A GRPO-Based Approach Using Google Tunix

[![Kaggle](https://img.shields.io/badge/Kaggle-Competition-blue)](https://www.kaggle.com/competitions/google-tunix-hackathon)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Google Tunix Hackathon Submission - Training models to show their work**

## Overview

This project implements Group Relative Policy Optimization (GRPO) to train Gemma 2B to generate structured reasoning traces before producing final answers. The model learns to "show its work" by outputting reasoning in a structured XML format.

### Output Format

```xml
<reasoning>step-by-step thinking process</reasoning>
<answer>final answer</answer>
```

## Project Structure

```
tunix-grpo-training/
├── configs/                  # Configuration files
├── src/                      # Source code
│   ├── data/                # Data handling
│   ├── models/              # Model utilities
│   ├── rewards/             # Reward functions
│   ├── training/            # Training logic
│   ├── inference/           # Inference utilities
│   └── utils/               # Utility functions
├── scripts/                  # Standalone scripts
├── notebooks/                # Jupyter notebooks
├── tests/                    # Unit tests
├── data/                     # Data directory
├── checkpoints/              # Model checkpoints
├── outputs/                  # Training outputs
└── docs/                     # Documentation
```

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/tunix-grpo-training.git
cd tunix-grpo-training

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install Tunix from GitHub
pip install git+https://github.com/google/tunix.git

# Install package in development mode
pip install -e .
```

### Training

```bash
# Quick training run (200 batches, 2 epochs)
python scripts/train.py --config configs/training_config.py

# Resume from checkpoint
python scripts/resume_training.py --checkpoint checkpoints/step_200

# Evaluate trained model
python scripts/evaluate.py --model outputs/models/final_model
```

### Using Notebooks

Open the Jupyter notebooks for interactive exploration:

```bash
jupyter notebook notebooks/03_full_training.ipynb
```

## Configuration

Edit configuration files in `configs/` to customize training:

- `base_config.py`: Base configuration class
- `model_config.py`: Model architecture settings
- `training_config.py`: Training hyperparameters
- `grpo_config.py`: GRPO algorithm parameters
- `dataset_config.py`: Dataset paths and preprocessing

## Key Features

- **GRPO Training**: Group Relative Policy Optimization for reasoning traces
- **LoRA Adaptation**: Parameter-efficient fine-tuning (rank=16, alpha=32)
- **Multi-Component Rewards**: Format, answer correctness, numeric extraction
- **TPU Optimized**: Designed for Kaggle TPU v5e-8 infrastructure
- **Checkpoint Resume**: Training across multiple sessions
- **Modular Design**: Clean separation of concerns

## Results

- **Format Compliance**: 95%+ within 200 steps
- **Training Time**: ~30-35 minutes on TPU v5e-8
- **Checkpoint Interval**: Every 50 steps
- **Resource Usage**: Well within 9-hour Kaggle session limit

## Documentation

- [Setup Guide](docs/setup.md)
- [Training Guide](docs/training_guide.md)
- [API Reference](docs/api_reference.md)
- [Troubleshooting](docs/troubleshooting.md)

## Testing

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest --cov=src tests/

# Run specific test module
pytest tests/test_rewards/test_reward_functions.py
```

## Development

```bash
# Format code
black src/ scripts/ tests/
isort src/ scripts/ tests/

# Lint code
flake8 src/ scripts/ tests/

# Type checking
mypy src/
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

```bibtex
@software{gemma_grpo_reasoning_2026,
  title={Training Gemma to Reason: A GRPO-Based Approach Using Google Tunix},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/tunix-grpo-training}
}
```

## Acknowledgments

- Google for the Tunix library and Gemma models
- Kaggle for providing TPU infrastructure
- Research community for GRPO and reasoning trace methodologies

## Contact

- **GitHub**: [@yourusername](https://github.com/yourusername)
- **Kaggle**: [@yourusername](https://www.kaggle.com/yourusername)
- **Email**: your.email@example.com

---

**Competition**: Google Tunix Hackathon - Train a model to show its work  
**Last Updated**: January 10, 2026
