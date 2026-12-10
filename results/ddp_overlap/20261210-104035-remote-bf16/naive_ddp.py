"""Starter for Problem (naive_ddp): 5 points.

Train a toy model by all-reducing each parameter's gradient after backward.
Verify that its weights match single-process training on the full batch.
Start with two CPU processes using Gloo.

Run after implementing:
    uv run python -m cs336_systems.naive_ddp
"""

import os
from copy import deepcopy

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn


WORLD_SIZE = 2
BACKEND = "gloo"
BATCH_SIZE = 20  # Global batch size; must be divisible by WORLD_SIZE.
TRAIN_STEPS = 5
LEARNING_RATE = 0.1


def average_gradients(model, world_size):
    # TODO: All-reduce each parameter gradient separately, then average it.
    #       Skip parameters with no gradient (use the same toy model on all ranks).
    # raise NotImplementedError("Implement gradient averaging after backward")
    for param in model.parameters():
        if param.grad is not None:
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad.div_(world_size)

def train_and_verify(rank, world_size):
    # TODO: Initialize the process group with BACKEND.
    # TODO: Create a small toy model with identical initial weights on all ranks.
    #       Make a separate reference model starting from those same weights.
    # TODO: Generate the same random global inputs and targets on every rank.
    #       Give each rank an equal, disjoint slice of the global batch.
    # TODO: Create separate optimizers for the distributed and reference models.
    # TODO: For each training step:
    #       - Zero gradients and train the reference on the full batch.
    #       - Zero gradients and run local forward/backward with a mean loss.
    #       - Call average_gradients() before the distributed optimizer step.
    #       - Use torch.testing.assert_close() to compare every parameter
    #         against the reference on every rank (allow floating-point tolerance).
    # TODO: Print success on rank 0 only after all checks pass.
    # TODO: Destroy the process group in a finally block.
    # raise NotImplementedError("Implement toy training and equivalence checks")
    assert BATCH_SIZE % world_size == 0
    dist.init_process_group(BACKEND, rank=rank, world_size=world_size)
    try:
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 5))
        reference_model = deepcopy(model)
        optim = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
        reference_optim = torch.optim.SGD(reference_model.parameters(), lr=LEARNING_RATE)
        loss_fn = nn.MSELoss()

        x = torch.randn(BATCH_SIZE, 10)
        y = torch.randn(BATCH_SIZE, 5)

        local_x = x.chunk(world_size, dim=0)[rank]
        local_y = y.chunk(world_size, dim=0)[rank]

        for step in range(TRAIN_STEPS):
            optim.zero_grad()
            loss = loss_fn(model(local_x), local_y)
            loss.backward()
            average_gradients(model, world_size)
            optim.step()
            print(f"step {step}: loss={loss.item():.4f}")

            reference_optim.zero_grad()
            reference_loss = loss_fn(reference_model(x), y)
            reference_loss.backward()
            reference_optim.step()
            print(f"step {step}: loss={reference_loss.item():.4f}")

            for param, ref_param in zip(model.parameters(), reference_model.parameters()):
                torch.testing.assert_close(param, ref_param)
    finally:
        dist.destroy_process_group()

def main():
    # TODO: Set MASTER_ADDR and MASTER_PORT for the single-node process group.
    # TODO: Use mp.spawn() to launch train_and_verify on WORLD_SIZE processes.
    # raise NotImplementedError("Implement the launcher")
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    mp.spawn(
        fn=train_and_verify,
        args=(WORLD_SIZE,), 
        nprocs=WORLD_SIZE, 
        join=True)

if __name__ == "__main__":
    main()
