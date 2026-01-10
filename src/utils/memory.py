"""Memory monitoring utilities for TPU/GPU."""

import functools
from typing import Optional

try:
    import jax
    import humanize
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False


def show_hbm_usage(label: str = "") -> None:
    """
    Display HBM (High Bandwidth Memory) usage per device.
    
    Args:
        label: Optional label to identify the measurement point
    """
    if not JAX_AVAILABLE:
        print("JAX not available. Cannot show HBM usage.")
        return
    
    fmt_size = functools.partial(humanize.naturalsize, binary=True)
    
    if label:
        print(f"\n--- HBM Usage: {label} ---")
    
    for device in jax.local_devices():
        stats = device.memory_stats()
        if stats:
            used = stats.get("bytes_in_use", 0)
            limit = stats.get("bytes_limit", 0)
            pct = (used / limit * 100) if limit > 0 else 0
            print(f"  {device}: {fmt_size(used)} / {fmt_size(limit)} ({pct:.1f}%)")
