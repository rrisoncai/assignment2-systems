"""Benchmark XL training with asynchronous per-parameter gradient reduction.

Run on two available GPUs, using the allocator from the baseline comparison:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0,1 \
        uv run python -m cs336_systems.benchmark_ddp_overlap
"""

import os
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW
from cs336_systems.benchmark_naive_ddp import (
    BACKEND,
    BENCH_ITERS,
    CONTEXT_LENGTH,
    GLOBAL_BATCH_SIZE,
    MODEL_CONFIG,
    ROPE_THETA,
    VOCAB_SIZE,
    WARMUP_ITERS,
    WORLD_SIZE,
)
from cs336_systems.ddp_individual_parameters import DDPIndividualParameters


def benchmark(rank, world_size):
    assert GLOBAL_BATCH_SIZE % world_size == 0
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(BACKEND, rank=rank, world_size=world_size)
    try:
        torch.manual_seed(0)
        model = BasicsTransformerLM(
            vocab_size=VOCAB_SIZE,
            context_length=CONTEXT_LENGTH,
            rope_theta=ROPE_THETA,
            **MODEL_CONFIG,
        ).to(device=device, dtype=torch.bfloat16)
        model = DDPIndividualParameters(model)
        optim = AdamW(model.parameters())

        torch.manual_seed(100 + rank)
        shape = (GLOBAL_BATCH_SIZE // world_size, CONTEXT_LENGTH)
        local_x = torch.randint(VOCAB_SIZE, shape, device=device)
        local_y = torch.randint(VOCAB_SIZE, shape, device=device)

        for _ in range(WARMUP_ITERS):
            optim.zero_grad()
            logits = model(local_x)
            loss = cross_entropy(logits.reshape(-1, VOCAB_SIZE), local_y.reshape(-1))
            loss.backward()
            model.finish_gradient_synchronization()
            optim.step()

        dist.barrier()
        torch.cuda.synchronize()
        step_times = []

        for _ in range(BENCH_ITERS):
            step_start = time.perf_counter()
            optim.zero_grad()
            logits = model(local_x)
            loss = cross_entropy(logits.reshape(-1, VOCAB_SIZE), local_y.reshape(-1))
            loss.backward()
            model.finish_gradient_synchronization()
            optim.step()
            torch.cuda.synchronize()
            step_times.append((time.perf_counter() - step_start) * 1000)

        rank_times = [None] * world_size
        dist.all_gather_object(rank_times, step_times)
        if rank == 0:
            step_ms = sum(
                max(times[i] for times in rank_times) for i in range(BENCH_ITERS)
            ) / BENCH_ITERS
            print(f"Step: {step_ms:.3f} ms")
    finally:
        dist.destroy_process_group()


def main():
    assert torch.cuda.device_count() >= WORLD_SIZE
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    mp.spawn(benchmark, args=(WORLD_SIZE,), nprocs=WORLD_SIZE, join=True)


if __name__ == "__main__":
    main()
