"""Benchmark XL training with asynchronous individual or bucketed reduction.

Run on two available GPUs, using the allocator from the baseline comparison:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0,1 \
        uv run python -m cs336_systems.benchmark_ddp_overlap

Add --bucket-size-mb 1 (or 10, 100, 1000) to benchmark bucketed DDP.
"""

import argparse
import json
import os
import statistics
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
from cs336_systems.ddp_bucketed import DDPBucketed


def benchmark(rank, world_size, bucket_size_mb=None):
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
        model = (
            DDPIndividualParameters(model) if bucket_size_mb is None
            else DDPBucketed(model, bucket_size_mb)
        )
        optim = AdamW(model.parameters())

        torch.manual_seed(100 + rank)
        shape = (GLOBAL_BATCH_SIZE // world_size, CONTEXT_LENGTH)
        local_x = torch.randint(VOCAB_SIZE, shape, device=device)
        local_y = torch.randint(VOCAB_SIZE, shape, device=device)

        for _ in range(WARMUP_ITERS):
            if bucket_size_mb is not None:
                model.start_train_batch()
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
            if bucket_size_mb is not None:
                model.start_train_batch()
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
            max_rank_ms = [
                max(times[i] for times in rank_times) for i in range(BENCH_ITERS)
            ]
            step_ms = statistics.mean(max_rank_ms)
            buckets = (
                [[p] for p in model.parameters() if p.requires_grad]
                if bucket_size_mb is None else model.buckets
            )
            result = {
                "mode": "individual" if bucket_size_mb is None else "bucketed",
                "bucket_size_mb": bucket_size_mb,
                "bucket_bytes": [sum(p.numel() * p.element_size() for p in b) for b in buckets],
                "step_ms": step_ms,
                "step_std_ms": statistics.pstdev(max_rank_ms),
                "max_rank_step_ms": max_rank_ms,
                "rank_step_ms": rank_times,
                "final_loss": loss.item(),
                "world_size": world_size,
                "model_config": MODEL_CONFIG,
                "vocab_size": VOCAB_SIZE,
                "context_length": CONTEXT_LENGTH,
                "global_batch_size": GLOBAL_BATCH_SIZE,
                "dtype": "bfloat16",
                "warmup_iters": WARMUP_ITERS,
                "bench_iters": BENCH_ITERS,
            }
            print(f"Step: {step_ms:.3f} ms")
            print("RESULT " + json.dumps(result))
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket-size-mb", type=float, choices=[1, 10, 100, 1000])
    args = parser.parse_args()
    assert torch.cuda.device_count() >= WORLD_SIZE
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    mp.spawn(benchmark, args=(WORLD_SIZE, args.bucket_size_mb), nprocs=WORLD_SIZE, join=True)


if __name__ == "__main__":
    main()
