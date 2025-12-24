"""
Configuration utilities for Dr.E framework.

This module provides helper functions for loading and updating configurations,
including training config, dataset config, and PEFT config.
"""

import inspect
from dataclasses import asdict
from peft import LoraConfig
from configs.training import train_config
from configs.peft import lora_config
from configs import datasets
from utils.dataset_utils import DATASET_PREPROC


def update_config(config, **kwargs):
    """
    Update configuration object with keyword arguments.
    
    Supports:
    - Direct attribute updates
    - Nested config updates (e.g., --some_config.some_param=value)
    
    Args:
        config: Configuration object (or tuple/list of configs)
        **kwargs: Key-value pairs to update
    """
    if isinstance(config, (tuple, list)):
        for c in config:
            update_config(c, **kwargs)
    else:
        for k, v in kwargs.items():
            if hasattr(config, k):
                setattr(config, k, v)
            elif "." in k:
                # Handle nested config: --some_config.some_param=True
                config_name, param_name = k.split(".")
                if type(config).__name__ == config_name:
                    if hasattr(config, param_name):
                        setattr(config, param_name, v)
                    else:
                        print(f"Warning: {config_name} does not accept parameter: {k}")
            elif isinstance(config, train_config):
                print(f"Warning: unknown parameter {k}")


def generate_dataset_config(train_config, kwargs):
    """
    Generate dataset-specific configuration.
    
    Args:
        train_config: Training configuration
        kwargs: Additional keyword arguments
        
    Returns:
        Dataset configuration object
    """
    names = tuple(DATASET_PREPROC.keys())

    assert train_config.dataset in names, f"Unknown dataset: {train_config.dataset}"

    dataset_config = {k: v for k, v in inspect.getmembers(datasets)}[train_config.dataset]()
    update_config(dataset_config, **kwargs)

    return dataset_config


def generate_peft_config(kwargs):
    """
    Generate PEFT (LoRA) configuration.
    
    Args:
        kwargs: Keyword arguments to override defaults
        
    Returns:
        LoraConfig object
    """
    config = lora_config()
    update_config(config, **kwargs)
    params = asdict(config)
    peft_config = LoraConfig(**params)
    return peft_config
