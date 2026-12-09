"""Assignment 2 flash_benchmarking: causal, batch-one attention on the local GPU."""

import argparse
import csv
import gc
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch._functorch.config
import triton
import triton.testing
from torch._dynamo.utils import counters

from cs336_basics.model import scaled_dot_product_attention
from cs336_systems.flash_attention import FlashAttentionTriton


def measure(q, k, v, grad_o, variant, phase):
    if variant == "pytorch":
        positions = torch.arange(q.shape[1], device=q.device)
        mask = positions[:, None] >= positions[None, :]

        def forward():
            return scaled_dot_product_attention(q, k, v, mask)
    else:
        def forward():
            return FlashAttentionTriton.apply(q, k, v, True)

    if phase == "forward":
        operation = forward
    elif phase == "backward":
        out = forward()

        def operation():
            return torch.autograd.grad(out, (q, k, v), grad_o, retain_graph=True)
    else:
        def operation():
            return torch.autograd.grad(forward(), (q, k, v), grad_o)

    # Exclude compilation and CUDA initialization from the measured repetitions.
    operation()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ms = triton.testing.do_bench(operation, warmup=25, rep=100, return_mode="median")
    assert math.isfinite(ms) and ms > 0, f"Invalid latency: {ms}"
    return ms, torch.cuda.max_memory_allocated() / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="only N=128, D=64, both dtypes")
    parser.add_argument("--output", type=Path, default=Path("results/flash_attention/benchmark.csv"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")

    torch.set_float32_matmul_precision("highest")
    # The sweep has 80 shapes/dtypes; avoid fallback to eager after eight specializations.
    torch._dynamo.config.automatic_dynamic_shapes = False
    torch._dynamo.config.cache_size_limit = 256
    # Backward-only timing reuses a graph, so saved buffers must survive each call.
    torch._functorch.config.donated_buffer = False
    seq_lens = [128] if args.quick else [2**i for i in range(7, 17)]
    dimensions = [64] if args.quick else [16, 32, 64, 128]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__).resolve(), root / "cs336_systems/flash_attention.py",
               root / "cs336-basics/cs336_basics/model.py", root / "cs336-basics/cs336_basics/nn_utils.py",
               root / "uv.lock"]
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(),
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "torch": torch.__version__, "triton": triton.__version__, "cuda": torch.version.cuda,
        "batch_size": 1, "causal": True, "seed": 0,
        "seq_lens": seq_lens, "head_dims": dimensions, "dtypes": ["float32", "bfloat16"],
        "warmup_ms": 25, "rep_ms": 100, "statistic": "median", "tile": [32, 32],
        "pytorch_float32_matmul_precision": torch.get_float32_matmul_precision(),
        "triton_float32_dot_precision": "default (TF32 on this GPU)",
        "forward_requires_grad": True, "backward_uses_retained_graph": True,
        "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    meta_path = args.output.with_suffix(".json")
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    fields = ["dtype", "seq_len", "d", "variant", "phase", "status", "ms", "peak_allocated_mib", "error"]
    errors = 0
    counts = {"OK": 0, "OOM": 0, "ERROR": 0}
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for dtype in (torch.float32, torch.bfloat16):
            for seq_len in seq_lens:
                for d in dimensions:
                    torch.manual_seed(0)
                    q, k, v = [torch.randn(1, seq_len, d, device="cuda", dtype=dtype, requires_grad=True)
                               for _ in range(3)]
                    grad_o = torch.randn_like(q)
                    for variant in ("pytorch", "triton"):
                        for phase in ("forward", "backward", "end_to_end"):
                            row = dict(dtype=str(dtype).removeprefix("torch."), seq_len=seq_len,
                                       d=d, variant=variant, phase=phase, status="OK", ms="",
                                       peak_allocated_mib="", error="")
                            try:
                                ms, peak = measure(q, k, v, grad_o, variant, phase)
                                row.update(ms=ms, peak_allocated_mib=peak)
                            except torch.OutOfMemoryError as exc:
                                row.update(status="OOM", error=str(exc))
                            except Exception as exc:
                                row.update(status="ERROR", error=f"{type(exc).__name__}: {exc}")
                                errors += 1
                            counts[row["status"]] += 1
                            writer.writerow(row)
                            file.flush()
                            result = f"{row['ms']:.4f} ms" if row["status"] == "OK" else row["status"]
                            print(f"{row['dtype']} N={seq_len} D={d} {variant} {phase}: {result}", flush=True)
                            gc.collect()
                            torch.cuda.empty_cache()
                    del q, k, v, grad_o
    metadata.update(finished_utc=datetime.now(timezone.utc).isoformat(), counts=counts,
                    dynamo_stats=dict(counters["stats"]), graph_breaks=dict(counters["graph_break"]))
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    assert sum(counts.values()) == len(seq_lens) * len(dimensions) * 2 * 2 * 3
    print(f"Results: {args.output}; counts: {counts}", flush=True)
    if errors:
        raise SystemExit(f"{errors} non-OOM errors; inspect the CSV before using the results")


if __name__ == "__main__":
    main()
