"""
Weights & Biases utilities for Dr.E framework.

This module provides helper functions for setting up W&B logging.
"""

import dataclasses
import wandb
from configs.wandb import wandb_config as WANDB_CONFIG
from utils.config_utils import update_config


def setup_wandb(train_config, **kwargs):
    """
    Initialize W&B run for experiment tracking.
    
    Args:
        train_config: Training configuration
        **kwargs: Additional W&B configuration
        
    Returns:
        wandb.Run object
    """
    wandb_config = WANDB_CONFIG()
    update_config(wandb_config, **kwargs)
    init_dict = dataclasses.asdict(wandb_config)
    run = wandb.init(**init_dict)
    run.config.update(train_config)
    return run
