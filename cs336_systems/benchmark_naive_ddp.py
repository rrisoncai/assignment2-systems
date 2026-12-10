"""Starter for Problem (naive_ddp_benchmarking): 3 points.

Benchmark the XL language model with naive DDP on one node and two GPUs.
Report mean training-step time, gradient-communication time, and their ratio
in writeup.md. Reuse average_gradients() from the toy correctness check.

Run after implementing (choose two available GPUs):
    CUDA_VISIBLE_DEVICES=0,1 uv run python -m cs336_systems.benchmark_naive_ddp
"""

import os
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from benchmark import MODEL_SPECS
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW
from cs336_systems.naive_ddp import average_gradients


WORLD_SIZE = 2
BACKEND = "nccl"
MODEL_CONFIG = MODEL_SPECS["xl"]
VOCAB_SIZE = 10_000
CONTEXT_LENGTH = 512
ROPE_THETA = 10_000
GLOBAL_BATCH_SIZE = 4
WARMUP_ITERS = 5
BENCH_ITERS = 10

def average_gradients_flat(model, world_size):
    grads = []
    for param in model.parameters():
        if param.grad is not None:
            grads.append(param.grad)

    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat.div_(world_size)

    offset = 0
    for g in grads:
        size = g.numel()
        g.copy_(flat[offset : offset + size].view_as(g))
        offset += size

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
        optim = AdamW(model.parameters())

        torch.manual_seed(100 + rank)
        shape = (GLOBAL_BATCH_SIZE // world_size, CONTEXT_LENGTH)
        local_x = torch.randint(VOCAB_SIZE, shape, device=device)
        local_y = torch.randint(VOCAB_SIZE, shape, device=device)

        for step in range(WARMUP_ITERS):
            optim.zero_grad()
            logits = model(local_x)
            loss = cross_entropy(logits.reshape(-1, VOCAB_SIZE), local_y.reshape(-1))
            loss.backward()
            average_gradients_flat(model, world_size)
            optim.step()

        dist.barrier()
        torch.cuda.synchronize()
        step_times = []
        comm_times = []

        for step in range(BENCH_ITERS):
            step_start = time.perf_counter()
            optim.zero_grad()
            logits = model(local_x)
            loss = cross_entropy(logits.reshape(-1, VOCAB_SIZE), local_y.reshape(-1))
            loss.backward()
            torch.cuda.synchronize()
            comm_start = time.perf_counter()
            average_gradients_flat(model, world_size)
            torch.cuda.synchronize()
            comm_end = time.perf_counter()
            optim.step()
            torch.cuda.synchronize()
            step_end = time.perf_counter()
            step_times.append((step_end - step_start) * 1000)
            comm_times.append((comm_end - comm_start) * 1000)

        rank_times = [None] * world_size
        dist.all_gather_object(rank_times, (step_times, comm_times))

        if rank == 0:
            step_ms = sum(
                max(times[0][i] for times in rank_times)
                for i in range(BENCH_ITERS)
            ) / BENCH_ITERS
            comm_ms = sum(
                max(times[1][i] for times in rank_times)
                for i in range(BENCH_ITERS)
            ) / BENCH_ITERS

            print(f"Step: {step_ms:.3f} ms")
            print(f"Communication: {comm_ms:.3f} ms ({100 * comm_ms / step_ms:.1f}%)")

    finally:
        dist.destroy_process_group()

def main():
    assert torch.cuda.device_count() >= WORLD_SIZE
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    mp.spawn(
        benchmark,
        args=(WORLD_SIZE,),
        nprocs=WORLD_SIZE,
        join=True,
    )


if __name__ == "__main__":
    main()
