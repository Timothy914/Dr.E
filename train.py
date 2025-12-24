"""
Training script for Dr.E model.

This script handles the complete training pipeline including:
- Configuration loading and setup
- Dataset preprocessing
- Model initialization with optional quantization
- Training loop with validation and early stopping
- Final evaluation on test set

Usage:
    python train.py --llm_path /path/to/Llama-2-7b-hf --dataset cora_dataset
"""

import os
import warnings
from warnings import warn
import random
import fire
import numpy as np
import torch
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
import dgl
import dgl.graphbolt as gb
from peft import get_peft_model, PeftModel
from accelerate.utils import is_cuda_available

from configs.training import train_config as TRAIN_CONFIG
from configs.quantization import quantization_config as QUANTIZATION_CONFIG
from utils.config_utils import (
    update_config,
    generate_dataset_config,
    generate_peft_config
)
from utils.dataset_utils import get_preprocessed_dataset
from utils.train_utils import print_model_size, train
from utils.wandb_utils import setup_wandb
from models.model import DRE


def main(**kwargs):
    """
    Main training function.
    
    Args:
        **kwargs: Command line arguments to override default config
    """
    # Load and update configuration
    train_config = TRAIN_CONFIG()
    update_config(train_config, **kwargs)
    
    # Set random seeds for reproducibility
    random.seed(train_config.seed)
    np.random.seed(train_config.seed)
    torch.manual_seed(train_config.seed)
    if is_cuda_available():
        torch.cuda.manual_seed(train_config.seed)
    dgl.random.seed(train_config.seed)

    # Setup wandb logging if enabled
    wandb_run = None
    if train_config.use_wandb:
        wandb_run = setup_wandb(train_config, **kwargs)

    # Load dataset
    dataset_config = generate_dataset_config(train_config, kwargs)
    dataset = get_preprocessed_dataset(dataset_config)

    # Create dataloaders
    def create_dataloader(item_set, train_config, shuffle=True):
        """Create a GraphBolt dataloader for the given item set."""
        datapipe = gb.ItemSampler(item_set, batch_size=train_config.batch_size, shuffle=shuffle)
        datapipe = datapipe.sample_neighbor(
            dataset.graph, 
            [eval(fanout) for fanout in train_config.fan_out.split(",")]
        )
        datapipe = datapipe.fetch_feature(dataset.feature, node_feature_keys=["feat"])
        datapipe = datapipe.copy_to(train_config.device)
        return gb.DataLoader(datapipe)

    train_dataloader = create_dataloader(dataset.train_set, train_config, shuffle=True)
    valid_dataloader = create_dataloader(dataset.valid_set, train_config, shuffle=False)
    test_dataloader = create_dataloader(dataset.test_set, train_config, shuffle=False)

    # Setup quantization
    bnb_config = None
    if train_config.quantization:
        if isinstance(train_config.quantization, bool):
            warn(
                "Quantization (--quantization) is a boolean, please specify '4bit' or '8bit'. "
                "Defaulting to '8bit'.",
                FutureWarning
            )
            train_config.quantization = "8bit"

        quant_config = QUANTIZATION_CONFIG()
        update_config(quant_config, **kwargs)
        bnb_config = quant_config.create_bnb_config(train_config.quantization)

    # Initialize model
    train_config.gnn_input_dim = dataset.feature.size('node', None, 'feat')[0]
    train_config.gnn_hidden_dims = [eval(dims) for dims in train_config.gnn_hidden_dims.split(",")]
    train_config.num_tokens = [eval(dims) for dims in train_config.num_tokens.split(",")]
    
    model = DRE(train_config, bnb_config, dataset)
    model = model.to(train_config.device)

    print_model_size(model, train_config)
    
    # Setup PEFT (LoRA)
    if train_config.use_peft:
        if train_config.from_peft_checkpoint:
            model.llm = PeftModel.from_pretrained(
                model.llm, train_config.from_peft_checkpoint, is_trainable=True
            )
            peft_config = model.llm.peft_config()
        else:
            peft_config = generate_peft_config(kwargs)
            model.llm = get_peft_model(model.llm, peft_config)
        if wandb_run:
            wandb_run.config.update(peft_config)
        model.llm.print_trainable_parameters()

    # Setup optimizer with separate learning rates for GNN and LLM
    gnn_params = (
        list(model.gnn.parameters()) +
        list(model.norms.parameters()) +
        list(model.input_proj.parameters()) +
        list(model.edge_predictor.parameters()) +
        list(model.feat_rec.parameters()) +
        list(model.label_rec.parameters())
    )
    
    optimizer = AdamW(
        [
            {'params': gnn_params, 'lr': train_config.gnn_lr},
            {'params': model.llm.parameters(), 'lr': train_config.llm_lr}
        ],
        weight_decay=train_config.weight_decay,
        eps=train_config.adam_eps
    )
    
    # Setup learning rate scheduler
    batch_per_epoch = len(dataset.train_set) // train_config.batch_size
    total_opt_steps = batch_per_epoch // train_config.gradient_accumulation_steps * train_config.num_epochs
    warmup_iters = int(total_opt_steps * train_config.warmup_ratio)
    
    if train_config.lr_scheduler == 'cosine':
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_iters, total_opt_steps)
    else:
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_iters, total_opt_steps)

    # Start training
    results = train(
        model, dataset, train_dataloader, valid_dataloader, test_dataloader,
        optimizer, scheduler, train_config.gradient_accumulation_steps, 
        train_config, wandb_run
    )

    # Print results
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    for k, v in results.items():
        print(f'{k}: {v}')
    
    if train_config.use_wandb:
        for k, v in results.items():
            wandb_run.summary[k] = v


if __name__ == "__main__":
    fire.Fire(main)
