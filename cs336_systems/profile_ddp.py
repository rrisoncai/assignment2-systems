"""Capture naive/overlapped XL DDP with Nsight's cudaProfilerApi range.

Use the same BF16 settings and expandable allocator as the timing benchmarks.
Example application command under nsys profile:
    .venv/bin/python -m cs336_systems.profile_ddp naive
"""

import argparse
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.cuda import nvtx

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW
from cs336_systems.benchmark_naive_ddp import (
    BACKEND, CONTEXT_LENGTH, GLOBAL_BATCH_SIZE, MODEL_CONFIG,
    ROPE_THETA, VOCAB_SIZE, WARMUP_ITERS, WORLD_SIZE,
)
from cs336_systems.ddp_individual_parameters import DDPIndividualParameters
from cs336_systems.naive_ddp import average_gradients


PROFILE_STEPS = 3


def profile(rank, world_size, mode):
    assert GLOBAL_BATCH_SIZE % world_size == 0
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(BACKEND, rank=rank, world_size=world_size)
    try:
        torch.manual_seed(0)
        model = BasicsTransformerLM(
            vocab_size=VOCAB_SIZE, context_length=CONTEXT_LENGTH,
            rope_theta=ROPE_THETA, **MODEL_CONFIG,
        ).to(device=device, dtype=torch.bfloat16)
        if mode == "overlap":
            model = DDPIndividualParameters(model)
        optimizer = AdamW(model.parameters())
        torch.manual_seed(100 + rank)
        shape = (GLOBAL_BATCH_SIZE // world_size, CONTEXT_LENGTH)
        x = torch.randint(VOCAB_SIZE, shape, device=device)
        y = torch.randint(VOCAB_SIZE, shape, device=device)

        def train_step():
            optimizer.zero_grad()
            with nvtx.range(f"rank_{rank}/forward"):
                logits = model(x)
                loss = cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))
            with nvtx.range(f"rank_{rank}/backward"):
                loss.backward()
            with nvtx.range(f"rank_{rank}/gradient_sync"):
                if mode == "naive":
                    torch.cuda.synchronize()
                    average_gradients(model, world_size)
                    torch.cuda.synchronize()
                else:
                    model.finish_gradient_synchronization()
            with nvtx.range(f"rank_{rank}/optimizer"):
                optimizer.step()
            torch.cuda.synchronize()

        for _ in range(WARMUP_ITERS):
            train_step()
        dist.barrier()
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            dist.barrier()
            torch.cuda.synchronize()
            for step in range(PROFILE_STEPS):
                with nvtx.range(f"rank_{rank}/step_{step}"):
                    train_step()
            dist.barrier()
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        if rank == 0:
            print(f"Captured {PROFILE_STEPS} {mode} steps after {WARMUP_ITERS} warmups")
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("naive", "overlap"))
    args = parser.parse_args()
    assert torch.cuda.device_count() >= WORLD_SIZE
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    mp.spawn(profile, args=(WORLD_SIZE, args.mode), nprocs=WORLD_SIZE, join=True)


if __name__ == "__main__":
    main()
