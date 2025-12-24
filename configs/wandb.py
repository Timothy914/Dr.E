"""
Weights & Biases configuration for Dr.E framework.
"""

from typing import Optional
from dataclasses import dataclass


@dataclass
class wandb_config:
    """W&B run configuration."""
    run_name: Optional[str] = "DRE"
    run_note: Optional[str] = None
