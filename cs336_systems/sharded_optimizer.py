"""Starter for Problem (optimizer_state_sharding): 15 points.

Every rank holds the complete model and synchronized gradients. Each rank's
local optimizer updates only its owned parameters, then broadcasts them.

Run after implementing:
    CUDA_VISIBLE_DEVICES='' uv run pytest tests/test_sharded_optimizer.py
"""

from typing import Any
import torch
import torch.distributed as dist
from torch.optim import Optimizer


class ShardedOptimizer(Optimizer):
    def __init__(self, params, optimizer_cls: type[Optimizer], **kwargs: Any):
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()
        self.param_to_rank = {}
        self.rank_numel = [0] * self.world_size
        self.optimizer_cls = optimizer_cls
        self.optimizer_kwargs = dict(kwargs)

        super().__init__(params, kwargs)

        local_groups = []
        for group in self.param_groups:
            local_params = [
                param for param in group["params"]
                if self.param_to_rank[param] == self.rank
            ]

            if local_params:
                local_group = dict(group)
                local_group["params"] = local_params
                local_groups.append(local_group)

        self.local_optimizer = (
            optimizer_cls(local_groups, **kwargs)
            if local_groups else None
        )



    def step(self, closure=None, **kwargs):
        loss = None
        if self.local_optimizer is not None:
            loss = self.local_optimizer.step(closure=closure, **kwargs)
        elif closure is not None:
            with torch.enable_grad():
                loss = closure()

        for param, owner in self.param_to_rank.items():
            dist.broadcast(param.detach(), src=owner)

        return loss

    def add_param_group(self, param_group: dict[str, Any]):
        super().add_param_group(param_group)

        for param in param_group["params"]:
            if param in self.param_to_rank:
                continue

            owner = min(
                range(self.world_size),
                key=lambda r: self.rank_numel[r],
            )
            self.param_to_rank[param] = owner
            self.rank_numel[owner] += param.numel()

        if not hasattr(self, "local_optimizer"):
            return

        local_params = [
            param for param in param_group["params"]
            if self.param_to_rank[param] == self.rank
        ]

        if not local_params:
            return

        local_group = dict(param_group)
        local_group["params"] = local_params

        if self.local_optimizer is None:
            self.local_optimizer = self.optimizer_cls(
                [local_group], **self.optimizer_kwargs
            )
        else:
            self.local_optimizer.add_param_group(local_group)