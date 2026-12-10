"""Starter for distributed_communication_single_node (5 points).

Benchmark float32 all-reduce: Gloo/CPU and NCCL/GPU, 2/4/6 processes,
and 1 MB / 10 MB / 100 MB / 1 GB tensors (decimal bytes below).
Deliverable: a table or plot and 2–3 sentences in writeup.md.
NCCL requires a distinct GPU for each process; start with Gloo on CPU.

Run after implementing:
    uv run python -m cs336_systems.benchmark_distributed_communication
"""

import os
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


WORLD_SIZES = (2, 4, 6)
DATA_SIZES_BYTES = (1_000_000, 10_000_000, 100_000_000, 1_000_000_000)
WARMUP_ITERS = 10
BENCH_ITERS = 100
BACKENDS = {"gloo", "nccl"}

def benchmark_all_reduce(rank, world_size, backend, data_size_bytes):
    # TODO: Select CPU or the rank's CUDA device; initialize the process group.
    # TODO: Allocate the requested number of bytes as a float32 tensor.
    # TODO: Warm up all-reduce, then measure repeated calls.
    #       Synchronize CUDA when timing GPU work; keep setup outside timing.
    # TODO: Gather timings from all ranks and report the result on rank 0.
    # TODO: Destroy the process group, including when an error occurs.
    # raise NotImplementedError("Implement the per-process all-reduce benchmark")   

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"

    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    else:
        device = torch.device("cpu")

    dist.init_process_group(backend, rank=rank, world_size=world_size)
    try:
        data = torch.zeros(data_size_bytes // 4, dtype=torch.float32, device=device)

        for _ in range(WARMUP_ITERS):
            dist.all_reduce(data)
        
        dist.barrier()

        if data.is_cuda:
            torch.cuda.synchronize(data.device)

        tic = time.perf_counter()

        for _ in range(BENCH_ITERS):
            dist.all_reduce(data)

        if data.is_cuda:
            torch.cuda.synchronize(data.device)

        toc = time.perf_counter()
        elapsed_ms = (toc - tic) * 1000
        average_ms = elapsed_ms / BENCH_ITERS

        rank_times = [None] * world_size
        dist.all_gather_object(rank_times, average_ms)

        if rank == 0:
            mean_ms = sum(rank_times) / world_size
            print(
                f"{backend}, processes={world_size}, "
                f"bytes={data_size_bytes}, latency={mean_ms:.3f} ms"
            )
    finally:
        dist.destroy_process_group()

def main():
    # TODO: Configure rendezvous address/port for this single-node run.
    # TODO: Sweep backends, world sizes and data sizes using mp.spawn.
    #       Skip NCCL settings requiring more GPUs than are available.
    # raise NotImplementedError("Implement the benchmark sweep")

    for backend in BACKENDS:
        for world_size in WORLD_SIZES:
            for data_size_bytes in DATA_SIZES_BYTES:
                if backend == "nccl" and world_size > torch.cuda.device_count():
                    continue
                mp.spawn(
                    fn=benchmark_all_reduce, 
                    args=(world_size, backend, data_size_bytes), 
                    nprocs=world_size, 
                    join=True)

if __name__ == "__main__":
    main()
