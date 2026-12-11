"""Compare XL training with replicated or sharded AdamW state on two GPUs.

Run each mode in a fresh process:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0,1 \
        uv run python -m cs336_systems.benchmark_sharded_optimizer [--sharded]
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
    BACKEND, BENCH_ITERS, CONTEXT_LENGTH, GLOBAL_BATCH_SIZE, MODEL_CONFIG,
    ROPE_THETA, VOCAB_SIZE, WARMUP_ITERS, WORLD_SIZE,
)
from cs336_systems.ddp_bucketed import DDPBucketed
from cs336_systems.sharded_optimizer import ShardedOptimizer

BUCKET_SIZE_MB = 100


def memory_snapshot(model, optimizer):
    torch.cuda.synchronize()
    local = optimizer.local_optimizer if isinstance(optimizer, ShardedOptimizer) else optimizer
    states = [] if local is None else [
        value for state in local.state.values() for value in state.values()
        if isinstance(value, torch.Tensor) and value.is_cuda
    ]
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    gradients = sum(p.grad.numel() * p.grad.element_size() for p in model.parameters() if p.grad is not None)
    state_bytes = sum(t.numel() * t.element_size() for t in states)
    allocated = torch.cuda.memory_allocated()
    return {
        "allocated_bytes": allocated,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "parameter_bytes": weights,
        "gradient_bytes": gradients,
        "optimizer_state_bytes": state_bytes,
        "other_live_bytes": allocated - weights - gradients - state_bytes,
        "optimizer_state_dtypes": sorted({str(t.dtype) for t in states}),
    }


def train_step(model, optimizer, local_x, local_y, profile=False):
    model.start_train_batch()
    optimizer.zero_grad()
    logits = model(local_x)
    loss = cross_entropy(logits.reshape(-1, VOCAB_SIZE), local_y.reshape(-1))
    loss.backward()
    model.finish_gradient_synchronization()
    before = memory_snapshot(model, optimizer) if profile else None
    optimizer.step()
    after = memory_snapshot(model, optimizer) if profile else None
    return loss.detach(), before, after


def benchmark(rank, world_size, sharded):
    assert GLOBAL_BATCH_SIZE % world_size == 0
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(BACKEND, rank=rank, world_size=world_size)
    try:
        torch.manual_seed(0)
        torch.cuda.reset_peak_memory_stats()
        model = BasicsTransformerLM(
            vocab_size=VOCAB_SIZE, context_length=CONTEXT_LENGTH,
            rope_theta=ROPE_THETA, **MODEL_CONFIG,
        ).to(device=device, dtype=torch.bfloat16)
        model = DDPBucketed(model, BUCKET_SIZE_MB)
        optimizer = (
            ShardedOptimizer(model.parameters(), AdamW)
            if sharded else AdamW(model.parameters())
        )
        after_init = memory_snapshot(model, optimizer)
        torch.manual_seed(100 + rank)
        shape = (GLOBAL_BATCH_SIZE // world_size, CONTEXT_LENGTH)
        local_x = torch.randint(VOCAB_SIZE, shape, device=device)
        local_y = torch.randint(VOCAB_SIZE, shape, device=device)

        torch.cuda.reset_peak_memory_stats()
        loss, first_before, first_after = train_step(model, optimizer, local_x, local_y, profile=True)
        for _ in range(WARMUP_ITERS - 1):
            loss, _, _ = train_step(model, optimizer, local_x, local_y)

        dist.barrier()
        torch.cuda.synchronize()
        step_times = []
        for _ in range(BENCH_ITERS):
            start = time.perf_counter()
            loss, _, _ = train_step(model, optimizer, local_x, local_y)
            torch.cuda.synchronize()
            step_times.append((time.perf_counter() - start) * 1000)
        timed_loss = loss.item()

        # Separate profiling step: reset peaks once, then retain the running
        # high-water mark through backward and the optimizer update.
        dist.barrier()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        loss, steady_before, steady_after = train_step(model, optimizer, local_x, local_y, profile=True)
        rank_result = {
            "rank": rank, "step_ms": step_times, "timed_final_loss": timed_loss,
            "profile_final_loss": loss.item(), "after_init": after_init,
            "first_before_optimizer": first_before, "first_after_optimizer": first_after,
            "steady_before_optimizer": steady_before, "steady_after_optimizer": steady_after,
            "owned_numel": optimizer.rank_numel[rank] if sharded else sum(p.numel() for p in model.parameters()),
        }
        ranks = [None] * world_size
        dist.all_gather_object(ranks, rank_result)
        if rank == 0:
            slowest = [max(r["step_ms"][i] for r in ranks) for i in range(BENCH_ITERS)]
            result = {
                "sharded": sharded, "step_ms": statistics.mean(slowest),
                "step_std_ms": statistics.pstdev(slowest), "max_rank_step_ms": slowest,
                "ranks": ranks, "world_size": world_size, "model_config": MODEL_CONFIG,
                "vocab_size": VOCAB_SIZE, "context_length": CONTEXT_LENGTH,
                "global_batch_size": GLOBAL_BATCH_SIZE, "bucket_size_mb": BUCKET_SIZE_MB,
                "dtype": "bfloat16", "warmup_iters": WARMUP_ITERS, "bench_iters": BENCH_ITERS,
            }
            print(f"Step: {result['step_ms']:.3f} ms", flush=True)
            print("RESULT " + json.dumps(result), flush=True)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sharded", action="store_true")
    args = parser.parse_args()
    assert torch.cuda.device_count() >= WORLD_SIZE
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    mp.spawn(benchmark, args=(WORLD_SIZE, args.sharded), nprocs=WORLD_SIZE, join=True)


if __name__ == "__main__":
    main()
