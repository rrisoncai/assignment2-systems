"""Starter for Problem (ddp_overlap_bucketed): 8 points.

Group gradients into buckets and launch one asynchronous all-reduce when
all gradients in a bucket are ready. Reuse the ideas from
ddp_individual_parameters.py and average_gradients_flat().

Run after implementing:
    uv run pytest tests/test_ddp.py
"""

import torch
import torch.distributed as dist
from torch import nn


class DDPBucketed(nn.Module):
    def __init__(self, module: nn.Module, bucket_size_mb: float | None):
        super().__init__()
        self.module = module
        # TODO: Get world size and broadcast all parameters from rank 0.
        # TODO: Group unique trainable parameters in reverse parameter order.
        #       Count bytes with numel() * element_size(); use decimal MB.
        #       None means no size limit; an oversized parameter gets its own bucket.
        #       Keep each bucket on one device and in one dtype.
        # TODO: Map parameters to buckets and initialize readiness/pending-work state.
        # TODO: Register one post-accumulation hook per trainable parameter.
        self.world_size = dist.get_world_size()
        with torch.no_grad():
            for param in self.module.parameters():
                dist.broadcast(param, src=0)
        
        limit_bytes = (
            float("inf") if bucket_size_mb is None
            else bucket_size_mb * 1_000_000
        )

        self.buckets = []
        bucket = []
        bucket_bytes = 0

        for param in reversed(list(self.module.parameters())):
            if not param.requires_grad:
                continue

            param_bytes = param.numel() * param.element_size()

            if bucket and (
                bucket_bytes + param_bytes > limit_bytes
                or param.dtype != bucket[0].dtype
                or param.device != bucket[0].device
            ):
                self.buckets.append(bucket)
                bucket = []
                bucket_bytes = 0

            bucket.append(param)
            bucket_bytes += param_bytes

        if bucket:
            self.buckets.append(bucket)
        
        self.param_to_bucket = {}
        self.ready_counts = [0] * len(self.buckets)
        self.next_bucket = 0
        self.pending = []

        for bucket_idx, bucket in enumerate(self.buckets):
            for param in bucket:
                self.param_to_bucket[param] = bucket_idx
                param.register_post_accumulate_grad_hook(self._on_gradient_ready)

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def start_train_batch(self):
        if self.pending:
            raise RuntimeError("Finsh prev gradient sync first")
        self.ready_counts = [0] * len(self.buckets)
        self.next_bucket = 0

    def _on_gradient_ready(self, parameter: torch.Tensor):
        bucket_idx = self.param_to_bucket[parameter]
        self.ready_counts[bucket_idx] += 1

        while self.next_bucket < len(self.buckets):
            bucket = self.buckets[self.next_bucket]

            if self.ready_counts[self.next_bucket] != len(bucket):
                break

            flat = torch.cat([p.grad.reshape(-1) for p in bucket])
            handle = dist.all_reduce(flat, op=dist.ReduceOp.SUM, async_op=True)

            self.pending.append((handle, flat, self.next_bucket))
            self.next_bucket += 1

    def finish_gradient_synchronization(self):
        for handle, flat, bucket_idx in self.pending:
            handle.wait()
            flat.div_(self.world_size)

            offset = 0
            for param in self.buckets[bucket_idx]:
                size = param.numel()
                param.grad.copy_(flat[offset:offset + size].view_as(param))
                offset += size

        self.pending.clear()
