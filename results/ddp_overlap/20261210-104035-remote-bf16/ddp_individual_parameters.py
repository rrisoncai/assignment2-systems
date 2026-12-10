"""Starter for Problem (ddp_overlap_individual_parameters): 5 points.

Wrap a model and start an asynchronous all-reduce as each gradient is ready.
The caller initializes the process group before constructing this wrapper.

Training order:
    loss = loss_fn(ddp_model(x), y)
    loss.backward()
    ddp_model.finish_gradient_synchronization()
    optimizer.step()

Run after implementing:
    uv run pytest tests/test_ddp_individual_parameters.py
"""

import torch
import torch.distributed as dist
from torch import nn


class DDPIndividualParameters(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        # TODO: Get the world size and prepare storage for pending reductions.
        # TODO: Broadcast every parameter from rank 0 under torch.no_grad().
        # TODO: Register _on_gradient_ready with register_post_accumulate_grad_hook
        #       on each parameter requiring gradients. Shared parameters need one hook.
        # raise NotImplementedError("Initialize broadcasts and gradient hooks")
        self.world_size = dist.get_world_size()
        self.pending = []

        with torch.no_grad():
            for param in self.module.parameters():
                dist.broadcast(param, src=0)

        for param in self.module.parameters():
            if param.requires_grad:
                param.register_post_accumulate_grad_hook(self._on_gradient_ready)

    def forward(self, *inputs, **kwargs):
        # TODO: Call the wrapped module with the supplied arguments.
        # raise NotImplementedError("Forward to the wrapped module")
        return self.module(*inputs, **kwargs)

    def _on_gradient_ready(self, parameter: torch.Tensor):
        handle = dist.all_reduce(
            parameter.grad,
            op=dist.ReduceOp.SUM,
            async_op=True,
        )
        self.pending.append((handle, parameter.grad))

    def finish_gradient_synchronization(self):
        for handle, grad in self.pending:
            handle.wait()
            grad.div_(self.world_size)
        self.pending.clear()
