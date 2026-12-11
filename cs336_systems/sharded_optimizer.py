"""Starter for Problem (optimizer_state_sharding): 15 points.

Every rank holds the complete model and synchronized gradients. Each rank's
local optimizer updates only its owned parameters, then broadcasts them.

Run after implementing:
    CUDA_VISIBLE_DEVICES='' uv run pytest tests/test_sharded_optimizer.py
"""

from typing import Any

import torch.distributed as dist
from torch.optim import Optimizer


class ShardedOptimizer(Optimizer):
    def __init__(self, params, optimizer_cls: type[Optimizer], **kwargs: Any):
        # TODO: Get rank/world size and initialize ownership bookkeeping.
        # TODO: Call super().__init__(params, kwargs). It calls add_param_group(),
        #       so initialize anything that method needs before calling super.
        # TODO: Build the local optimizer from only this rank's parameter shards,
        #       preserving group options. Handle a rank with no owned parameters.
        # Keep all parameters in the wrapper's groups so inherited zero_grad()
        # clears every model gradient, including parameters owned by other ranks.
        raise NotImplementedError("Initialize parameter ownership and local optimizer")

    def step(self, closure=None, **kwargs):
        # TODO: Call the local optimizer's step with closure/kwargs and retain loss.
        # TODO: Broadcast updated parameters from their owners in identical order
        #       on every rank, then return the loss.
        raise NotImplementedError("Update local parameters and broadcast them")

    def add_param_group(self, param_group: dict[str, Any]):
        # TODO: Register the full group via super().add_param_group(param_group).
        # TODO: Assign each unique parameter an owner deterministically, balancing
        #       element counts. Preserve group options in each local shard.
        # TODO: Support both initialization and groups added after initialization.
        raise NotImplementedError("Register and shard a parameter group")
