"""
Training configuration for Dr.E framework.

This module defines the hyperparameters and settings for training the Dr.E model,
including optimizer settings, GNN architecture, VQ parameters, and loss weights.
"""

from dataclasses import dataclass


@dataclass
class train_config:
    """Training configuration dataclass."""
    
    # Model settings
    model_name: str = 'Dr.E'
    llm_path: str = "/path/to/Llama-2-7b-hf"  # Update this path
    device: str = 'cuda:0'
    seed: int = 42
    dataset: str = "cora_dataset"
    output_dir: str = "./output/cora"
    
    # Training hyperparameters
    batch_size: int = 4
    num_epochs: int = 20
    max_train_step: int = 0  # 0 means no limit
    max_eval_step: int = 0   # 0 means no limit
    
    # Optimizer settings
    llm_lr: float = 1e-4      # Learning rate for LLM (LoRA)
    gnn_lr: float = 8e-4      # Learning rate for GNN
    adam_eps: float = 1e-8
    weight_decay: float = 1e-4
    gamma: float = 0.85
    warmup_ratio: float = 0.15
    lr_scheduler: str = 'cosine'  # 'cosine' or 'linear'
    gradient_clipping: bool = True
    gradient_clipping_threshold: float = 1.0
    
    # LLM settings
    quantization: str = '8bit'  # '4bit' or '8bit'
    context_length: int = 4096
    gradient_accumulation_steps: int = 4
    use_fp16: bool = False
    use_fast_kernels: bool = False
    use_peft: bool = True
    from_peft_checkpoint: str = ""
    
    # GNN architecture (3 layers with hidden dim 4096 matching LLM embedding)
    gnn_input_dim: int = 0  # Set automatically from dataset
    gnn_hidden_dims: str = '4096,4096,4096'
    fan_out: str = '15,15,15'  # Neighbor sampling fan-out per layer
    gnn_norm_type: str = 'layer'  # 'layer', 'batch', or 'none'
    gnn_activation: str = 'relu'
    num_negative_samples: int = 5
    gnn_dropout: float = 0.3
    drop_edge_rate: float = 0.1  # DropEdge regularization
    
    # Vector Quantization settings
    num_tokens: str = '3,3,3'  # K codes per view
    num_views: int = 3         # Number of views (1-hop, 2-hop, 3-hop)
    codebook_path: str = 'ckpts/codebook_dataset/word_embs.pt'
    word_path: str = 'ckpts/codebook_dataset/words.txt'
    vq_temperature: float = 0.3  # Temperature for soft token selection
    
    # Loss function weights
    lamb_feat: float = 0.05   # Feature reconstruction loss weight
    lamb_edge: float = 0.02   # Edge reconstruction loss weight
    lamb_label: float = 0.2   # Label prediction loss weight
    lamb_llm: float = 1.0     # LLM loss weight (main objective)
    beta_commit: float = 0.2  # VQ commitment loss weight
    label_smoothing: float = 0.05
    
    # Other settings
    num_workers_dataloader: int = 0
    run_validation: bool = True
    use_wandb: bool = False
    save_model: bool = False
    save_metrics: bool = False
    use_profiler: bool = False
    flop_counter: bool = False
    early_stopping: bool = True
    early_stopping_patience: int = 5
