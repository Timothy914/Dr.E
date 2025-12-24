"""
FLOP counting utilities for Dr.E framework.

This module provides a context manager for measuring floating point operations
during model training, useful for performance profiling.
"""

from typing import Any, Dict, List, Optional, Union
import time
import torch
from torch.utils.flop_counter import FlopCounterMode


class FlopMeasure(FlopCounterMode):
    """
    Custom FLOP counter with warmup support.
    
    Extends PyTorch's FlopCounterMode to support warmup steps before
    counting begins, ensuring accurate measurements.
    
    Example:
        >>> model = ...
        >>> with FlopMeasure(model, warmup_step=3) as flop_counter:
        ...     for batch in dataloader:
        ...         model(batch)
        ...         flop_counter.step()
    """

    def __init__(
        self,
        mods: Optional[Union[torch.nn.Module, List[torch.nn.Module]]] = None,
        depth: int = 2,
        display: bool = True,
        custom_mapping: Dict[Any, Any] = None,
        rank=None,
        warmup_step: int = 3,
    ):
        """
        Initialize FLOP counter.
        
        Args:
            mods: Module(s) to track
            depth: Depth for hierarchical output
            display: Whether to display results
            custom_mapping: Custom operation mapping
            rank: Distributed rank (for multi-GPU)
            warmup_step: Number of warmup steps before counting
        """
        super().__init__(mods, depth, display, custom_mapping)
        self.rank = rank
        self.warmup_step = warmup_step
        self.start_time = 0
        self.end_time = 0

    def step(self):
        """Advance one step, handling warmup."""
        if self.warmup_step >= 0:
            self.warmup_step -= 1
        if self.warmup_step == 0 and self.start_time == 0:
            self.start_time = time.time()
        elif self.warmup_step == -1 and self.start_time != 0 and self.end_time == 0:
            self.end_time = time.time()

    def __enter__(self):
        if self.warmup_step == 0:
            self.start_time = time.time()
        super().__enter__()
        return self

    def is_done(self):
        """Check if FLOP counting is complete."""
        return self.warmup_step == -1

    def get_total_flops(self):
        """Get total FLOPs counted."""
        return super().get_total_flops()

    def get_flops_per_sec(self):
        """Get FLOPs per second."""
        if self.start_time == 0 or self.end_time == 0:
            print("Warning: FLOP count did not finish correctly")
            return 0
        return super().get_total_flops() / (self.end_time - self.start_time)

    def get_table(self, depth=2):
        """Get FLOP count table."""
        return super().get_table(depth)

    def __exit__(self, *args):
        if self.get_total_flops() == 0:
            print("Warning: Did not record any FLOPs. Skipping report.")
        else:
            if self.display and (self.rank is None or self.rank == 0):
                print(f"Total time: {self.end_time - self.start_time:.2f}s")
                print(f"TFLOPs/s: {self.get_flops_per_sec() / 1e12:.2f}")
                print("FLOP count table:")
                print(self.get_table(self.depth))
            self.display = False
        super().__exit__(*args)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        """Custom dispatch to only count FLOPs after warmup."""
        if self.warmup_step == 0:
            return super().__torch_dispatch__(func, types, args, kwargs)
        return func(*args, **kwargs)
