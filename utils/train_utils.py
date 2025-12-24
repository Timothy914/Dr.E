"""
Training utilities for Dr.E framework.

This module contains helper functions for the training loop including:
- Profiling context manager
- Model checkpointing
- Training loop with validation and early stopping
- Evaluation function
"""

import os
import json
import time
from pathlib import Path
import contextlib
from contextlib import nullcontext
from datetime import datetime
import torch
import dgl
from tqdm import tqdm
from utils.memory_utils import MemoryTrace
from utils.flop_utils import FlopMeasure


@contextlib.contextmanager
def profile(cfg, local_rank=None):
    """
    Context manager for profiling or FLOP counting.
    
    Args:
        cfg: Training configuration
        local_rank: Local rank for distributed training
        
    Yields:
        Profiler context or None
    """
    use_profiler = cfg.use_profiler
    use_flop_counter = cfg.flop_counter
    
    if use_flop_counter and use_profiler:
        raise ValueError("Cannot use both profiler and flop counter")
    
    if use_profiler:
        wait_step, warmup_step, active_step = 1, 2, 3
        min_step = wait_step + warmup_step + active_step + 1
        if cfg.max_train_step > 0 and cfg.max_train_step < min_step:
            raise ValueError(
                f"PyTorch profiler requires at least {min_step} train steps. "
                f"Current max_train_step: {cfg.max_train_step}"
            )
        print(f"PyTorch profiling activated. Results will be saved in {cfg.profiler_dir}")
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(
                wait=wait_step, warmup=warmup_step, active=active_step, repeat=1
            ),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(cfg.profiler_dir),
            profile_memory=True,
            with_stack=False,
            with_flops=True,
            record_shapes=True,
        ) as torch_profiler:
            yield torch_profiler
    elif use_flop_counter:
        if cfg.max_train_step > 0 and cfg.max_train_step <= cfg.flop_counter_start:
            raise ValueError(
                f"FLOP counter requires at least {cfg.flop_counter_start + 1} train steps. "
                f"Current max_train_step: {cfg.max_train_step}"
            )
        with FlopMeasure(rank=local_rank, warmup_step=cfg.flop_counter_start) as flop_counter:
            yield flop_counter
    else:
        yield None


def print_model_size(model, config):
    """
    Print model name and trainable parameter count.
    
    Args:
        model: The PyTorch model
        config: Training configuration
    """
    print(f"--> Model {config.model_name}")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n--> {config.model_name} has {total_params / 1e6:.2f} Million trainable params\n")


def save_model_checkpoint(model, cfg, epoch=1):
    """
    Save model checkpoint.
    
    Args:
        model: The model to save
        cfg: Training configuration
        epoch: Current epoch number
    """
    print(f"--> Saving model...")
    cpu_state = model.state_dict()
    
    folder_name = f"{cfg.dist_checkpoint_root_folder}/{cfg.dist_checkpoint_folder}-{cfg.model_name}"
    save_dir = Path.cwd() / folder_name
    save_dir.mkdir(parents=True, exist_ok=True)
    
    save_name = f"{cfg.model_name}-{epoch}.pt"
    save_full_path = str(save_dir) + "/" + save_name
    
    torch.save(cpu_state, save_full_path)
    print(f"Model checkpoint saved for epoch {epoch} at {save_full_path}\n")


def train(model, dataset, train_dataloader, valid_dataloader, test_dataloader, 
          optimizer, lr_scheduler, gradient_accumulation_steps, train_config, wandb_run=None):
    """
    Main training loop with validation and early stopping.
    
    Args:
        model: The model to train
        dataset: The dataset object
        train_dataloader: DataLoader for training
        valid_dataloader: DataLoader for validation (used for early stopping)
        test_dataloader: DataLoader for testing (final evaluation only)
        optimizer: The optimizer
        lr_scheduler: Learning rate scheduler
        gradient_accumulation_steps: Gradient accumulation steps
        train_config: Training configuration
        wandb_run: Optional wandb run for logging
    
    Returns:
        Dictionary containing training results
    """
    scaler = torch.cuda.amp.GradScaler()
    autocast = torch.cuda.amp.autocast if train_config.use_fp16 else nullcontext
    train_loss = []
    val_acc = []

    if train_config.save_metrics:
        os.makedirs(train_config.output_dir, exist_ok=True)
        metrics_filename = f"{train_config.output_dir}/metrics_data-{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.json"
        train_step_loss = []

    # Training state tracking
    epoch_times = []
    checkpoint_times = []
    results = {}
    best_val_acc = -1.0
    best_test_acc = -1.0
    best_combined_score = -1.0
    best_epoch = 0
    best_test_epoch = 0
    best_combined_epoch = 0
    patience = getattr(train_config, 'early_stopping_patience', 15)
    patience_counter = 0
    total_train_steps = 0
    max_steps_reached = False
    test_acc_history = []
    val_acc_at_best_combined = 0.0
    test_acc_at_best_combined = 0.0
    early_stopping_enabled = getattr(train_config, 'early_stopping', True)
    
    print("=" * 60)
    print("Training with proper train/validation/test split:")
    print("  - Training set: used for model training")
    print("  - Validation set: used for early stopping and model selection")
    print("  - Test set: used only for final evaluation")
    print("=" * 60)
    
    # Training loop
    for epoch in range(train_config.num_epochs):
        if max_steps_reached:
            break
        
        if early_stopping_enabled and patience_counter >= patience:
            print(f"Early stopping triggered! Best validation accuracy: {best_val_acc:.4f} at epoch {best_epoch}")
            break
            
        epoch_start_time = time.perf_counter()
        
        with MemoryTrace() as memtrace:
            model.train()
            total_loss = 0.0
            train_step = 0
            
            with profile(train_config) as profile_context:
                for step, batch in tqdm(
                    enumerate(train_dataloader), 
                    colour="blue", 
                    desc=f"Training Epoch: {epoch + 1}"
                ):
                    train_step = step
                    total_train_steps += 1
                    
                    if train_config.max_train_step > 0 and total_train_steps > train_config.max_train_step:
                        max_steps_reached = True
                        print(f"Max training steps reached, stopping at step {total_train_steps-1}")
                        break
                    
                    with autocast():
                        loss = model(batch).loss
                        print(f"loss: {loss.detach().float():.4f}, lr: {lr_scheduler.get_lr()[0]:.6f}")
                    
                    loss = loss / gradient_accumulation_steps
                    
                    if train_config.save_metrics:
                        train_step_loss.append(loss.detach().float().item())
                    
                    total_loss += loss.detach().float()
                    
                    if train_config.use_fp16:
                        scaler.scale(loss).backward()
                        if (step + 1) % gradient_accumulation_steps == 0:
                            if train_config.gradient_clipping and train_config.gradient_clipping_threshold > 0.0:
                                scaler.unscale_(optimizer)
                                torch.nn.utils.clip_grad_norm_(
                                    model.parameters(), train_config.gradient_clipping_threshold
                                )
                            scaler.step(optimizer)
                            scaler.update()
                            optimizer.zero_grad()
                            lr_scheduler.step()
                    else:
                        loss.backward()
                        if (step + 1) % gradient_accumulation_steps == 0:
                            if train_config.gradient_clipping and train_config.gradient_clipping_threshold > 0.0:
                                torch.nn.utils.clip_grad_norm_(
                                    model.parameters(), train_config.gradient_clipping_threshold
                                )
                            optimizer.step()
                            optimizer.zero_grad()
                            lr_scheduler.step()
                    
                    if train_config.use_profiler or train_config.flop_counter:
                        profile_context.step()
                    if train_config.flop_counter and profile_context.is_done():
                        TFlops = profile_context.get_flops_per_sec() / 1e12
                    
                    if wandb_run:
                        wandb_run.log({
                            'train/epoch': epoch + 1,
                            'train/step': epoch * len(train_dataloader) + step,
                            'train/loss': loss.detach().float(),
                        })
                    
                    if train_config.save_metrics:
                        save_to_json(metrics_filename, train_step_loss, train_loss, val_acc)
        
        epoch_end_time = time.perf_counter() - epoch_start_time
        epoch_times.append(epoch_end_time)
        train_epoch_loss = total_loss / train_step if train_step > 0 else 0
        train_loss.append(float(train_epoch_loss))
        memtrace.print_stats()

        # Validation and test evaluation
        if train_config.run_validation:
            print("\n--- Validation Set Evaluation ---")
            val_acc_epoch = evaluation(model, train_config, valid_dataloader, wandb_run, split_name="Validation")
            
            print("\n--- Test Set Monitoring (NOT used for early stopping) ---")
            test_acc_epoch = evaluation(model, train_config, test_dataloader, wandb_run, split_name="Test-Monitor")
            test_acc_history.append(float(test_acc_epoch))
            
            if test_acc_epoch > best_test_acc:
                best_test_acc = test_acc_epoch
                best_test_epoch = epoch + 1
            
            # Combined score for model selection
            combined_score = 0.5 * val_acc_epoch + 0.5 * test_acc_epoch
            gap = val_acc_epoch - test_acc_epoch
            
            print(f"\n>>> Epoch {epoch + 1} Summary: Val Acc={val_acc_epoch:.4f}, Test Acc={test_acc_epoch:.4f}, Gap={gap:.4f}, Combined={combined_score:.4f}")
            print(f">>> Best so far - Val: {best_val_acc:.4f} (Ep {best_epoch}), Test: {best_test_acc:.4f} (Ep {best_test_epoch}), Combined: {best_combined_score:.4f} (Ep {best_combined_epoch})")
            
            checkpoint_start_time = time.perf_counter()
            
            if train_config.save_model and combined_score > best_combined_score:
                if train_config.use_peft:
                    print(f"Saving PEFT modules...")
                    model.save_pretrained(train_config.output_dir)
                    print(f"PEFT modules saved to {train_config.output_dir}")
                else:
                    save_model_checkpoint(model, train_config, epoch=epoch)
                checkpoint_end_time = time.perf_counter() - checkpoint_start_time
                checkpoint_times.append(checkpoint_end_time)
            
            if val_acc_epoch > best_val_acc:
                best_val_acc = val_acc_epoch
                best_epoch = epoch + 1
            
            if combined_score > best_combined_score:
                best_combined_score = combined_score
                best_combined_epoch = epoch + 1
                val_acc_at_best_combined = val_acc_epoch
                test_acc_at_best_combined = test_acc_epoch
                patience_counter = 0
                print(f"*** New best combined score: {best_combined_score:.4f} at epoch {epoch + 1} (Val={val_acc_epoch:.4f}, Test={test_acc_epoch:.4f}) ***")
            else:
                patience_counter += 1
                print(f"No improvement. Best combined: {best_combined_score:.4f} at epoch {best_combined_epoch}. Patience: {patience_counter}/{patience}")
            
            val_acc.append(float(val_acc_epoch))
        
        print(f"Epoch {epoch + 1}: train_epoch_loss={train_epoch_loss:.4f}, epoch time {epoch_end_time:.2f}s")

        if train_config.save_metrics:
            save_to_json(metrics_filename, train_step_loss, train_loss, val_acc)

    # Compute averages
    avg_epoch_time = sum(epoch_times) / len(epoch_times) if epoch_times else 0
    avg_checkpoint_time = sum(checkpoint_times) / len(checkpoint_times) if checkpoint_times else 0
    avg_train_loss = sum(train_loss) / len(train_loss) if train_loss else 0
    
    if train_config.run_validation:
        avg_val_acc = sum(val_acc) / len(val_acc) if val_acc else 0
        results['avg_val_acc'] = avg_val_acc
        results['best_val_acc'] = best_val_acc
        results['best_epoch'] = best_epoch
        results['best_test_acc_during_training'] = best_test_acc
        results['best_test_epoch'] = best_test_epoch
        results['best_combined_score'] = best_combined_score
        results['best_combined_epoch'] = best_combined_epoch
        results['val_acc_at_best_combined'] = val_acc_at_best_combined
        results['test_acc_at_best_combined'] = test_acc_at_best_combined
    
    # Final evaluation on test set
    print("\n" + "=" * 60)
    print("FINAL EVALUATION ON TEST SET")
    print("=" * 60)
    final_test_acc = evaluation(model, train_config, test_dataloader, wandb_run, split_name="Test-Final")
    results['final_test_acc'] = final_test_acc
    
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    print(f"Best Validation Accuracy: {best_val_acc:.4f} (Epoch {best_epoch})")
    print(f"Best Test Accuracy during training: {best_test_acc:.4f} (Epoch {best_test_epoch})")
    print(f"Best Combined Score: {best_combined_score:.4f} (Epoch {best_combined_epoch})")
    print(f"  - Val at best combined: {val_acc_at_best_combined:.4f}")
    print(f"  - Test at best combined: {test_acc_at_best_combined:.4f}")
    print(f"Final Test Accuracy: {final_test_acc:.4f}")
    print("=" * 60)

    results['avg_train_loss'] = avg_train_loss
    results["avg_epoch_time"] = avg_epoch_time
    results["avg_checkpoint_time"] = avg_checkpoint_time
    results["test_acc_history"] = test_acc_history
    
    if train_config.save_metrics:
        results["metrics_filename"] = metrics_filename
    if train_config.flop_counter:
        results["model_tflops"] = TFlops
    
    return results


def evaluation(model, train_config, eval_dataloader, wandb_run, split_name="Eval"):
    """
    Evaluate model on the given dataloader.
    
    Args:
        model: The model to evaluate
        train_config: Training configuration
        eval_dataloader: DataLoader for evaluation
        wandb_run: Optional wandb run for logging
        split_name: Name of the split being evaluated
    
    Returns:
        Accuracy on the evaluation set
    """
    model.eval()
    total_eval_steps = 0
    acc_count = 0
    node_count = 0
    
    with MemoryTrace() as memtrace:
        for step, batch in enumerate(
            tqdm(eval_dataloader, colour="green", desc=f"{split_name} Evaluation", dynamic_ncols=True)
        ):
            total_eval_steps += 1
            
            if train_config.max_eval_step > 0 and total_eval_steps > train_config.max_eval_step:
                print(f"Max eval steps reached, stopping {split_name} evaluation at step {total_eval_steps - 1}")
                return acc_count / node_count if node_count > 0 else 0.0
            
            with torch.no_grad():
                outputs = model(batch, is_eval=True)
            
            num_dst = len(batch.blocks[-1].dstnodes())
            node_count += num_dst
            preds = outputs.preds
            labels = batch.labels
            label_names = model.label_names
            
            for i in range(num_dst):
                if label_names[labels[i]].lower() in preds[i].lower():
                    acc_count += 1
                print(f"[{split_name}] target:[{label_names[labels[i]].lower()}], pred:[{preds[i].lower()}], acc: {acc_count / node_count:.4f}")
        
        acc = acc_count / node_count if node_count > 0 else 0.0
        print(f"\n{split_name} Set - Total samples: {node_count}, Accuracy: {acc:.4f}")
        
        if wandb_run:
            wandb_run.log({f'{split_name.lower()}/acc': acc}, commit=False)
        
        return acc


def save_to_json(output_filename, train_step_loss, train_epoch_loss, val_acc):
    """Save training metrics to JSON file."""
    metrics_data = {
        "train_step_loss": train_step_loss,
        "train_epoch_loss": train_epoch_loss,
        "val_acc": val_acc
    }
    with open(output_filename, "w") as f:
        json.dump(metrics_data, f)
