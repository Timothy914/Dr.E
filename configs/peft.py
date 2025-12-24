"""
PEFT (LoRA) configuration for Dr.E framework.

This module defines the LoRA hyperparameters for parameter-efficient fine-tuning
of the LLM component.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class lora_config:
    """LoRA configuration for LLM fine-tuning."""
    
    r: int = 16  # LoRA rank
    lora_alpha: int = 32  # LoRA scaling factor (typically 2 * r)
    target_modules: List[str] = field(
        default_factory=lambda: [
            'q_proj', 'k_proj', 'v_proj', 'o_proj',  # Attention layers
            'gate_proj', 'down_proj', 'up_proj'       # MLP layers
        ]
    )
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    lora_dropout: float = 0.1
    inference_mode: bool = False
