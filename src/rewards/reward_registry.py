"""Reward function registry for managing and composing rewards."""

from typing import List, Callable, Dict
from dataclasses import dataclass


@dataclass
class RewardFunction:
    """Container for a reward function with metadata."""
    
    name: str
    function: Callable
    weight: float = 1.0
    description: str = ""


class RewardRegistry:
    """Registry for managing multiple reward functions."""
    
    def __init__(self):
        """Initialize empty reward registry."""
        self._rewards: Dict[str, RewardFunction] = {}
    
    def register(
        self,
        name: str,
        function: Callable,
        weight: float = 1.0,
        description: str = ""
    ) -> None:
        """
        Register a reward function.
        
        Args:
            name: Unique name for the reward function
            function: The reward function callable
            weight: Weight for combining rewards (default: 1.0)
            description: Human-readable description
        """
        self._rewards[name] = RewardFunction(
            name=name,
            function=function,
            weight=weight,
            description=description
        )
    
    def get(self, name: str) -> RewardFunction:
        """Get a registered reward function by name."""
        if name not in self._rewards:
            raise KeyError(f"Reward function '{name}' not found")
        return self._rewards[name]
    
    def get_all_functions(self) -> List[Callable]:
        """Get all registered reward functions as a list."""
        return [reward.function for reward in self._rewards.values()]
    
    def list_rewards(self) -> List[str]:
        """List all registered reward function names."""
        return list(self._rewards.keys())
    
    def remove(self, name: str) -> None:
        """Remove a reward function from the registry."""
        if name in self._rewards:
            del self._rewards[name]
    
    def clear(self) -> None:
        """Clear all registered reward functions."""
        self._rewards.clear()
    
    def __len__(self) -> int:
        """Return number of registered reward functions."""
        return len(self._rewards)
    
    def __repr__(self) -> str:
        """String representation of the registry."""
        return f"RewardRegistry(rewards={list(self._rewards.keys())})"
