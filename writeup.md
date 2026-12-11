# CS336 Spring 2025 — Assignment 2 (Systems) Writeup

Handout: [cs336_spring2025_assignment2_systems.pdf](./cs336_spring2025_assignment2_systems.pdf)

## Progress

| §  | Problem | Pts | Page | Status |
|----|---------|----:|-----:|--------|
| 1.1.3 | [benchmarking_script](#problem-benchmarking_script-4-points) | 4 | 3 | ✅ done |
| 1.1.4 | [nsys_profile](#problem-nsys_profile-5-points) | 5 | 5 | ✅ done |
| 1.1.5 | [mixed_precision_accumulation](#problem-mixed_precision_accumulation-1-point) | 1 | 6 | ✅ done |
| 1.1.5 | [benchmarking_mixed_precision](#problem-benchmarking_mixed_precision-2-points) | 2 | 7 | ✅ done |
| 1.1.6 | [memory_profiling](#problem-memory_profiling-4-points) | 4 | 8 | ✅ done |
| 1.2.1 | [pytorch_attention](#problem-pytorch_attention-2-points) | 2 | 9 | ✅ done |
| 1.3   | [torch_compile](#problem-torch_compile-2-points) | 2 | 10 | ✅ done |
| 1.3.2 | [flash_forward](#problem-flash_forward-15-points) | 15 | 19 | ✅ done |
| 1.3.2 | [flash_backward](#problem-flash_backward-5-points) | 5 | 21 | ✅ done |
| 1.3.2 | [flash_benchmarking](#problem-flash_benchmarking-5-points) | 5 | 21 | ✅ local sweep; H100 pending |
| 2.1   | [distributed_communication_single_node](#problem-distributed_communication_single_node-5-points) | 5 | 26 | CPU + 2/4 GPU done; 6 GPU pending |
| 2.2   | [naive_ddp](#problem-naive_ddp-5-points) | 5 | 27 | ✅ done; verified on 2 CPU ranks |
| 2.2   | [naive_ddp_benchmarking](#problem-naive_ddp_benchmarking-3-points) | 3 | 27 | ✅ done; 2 GPU BF16 baseline |
| 2.3.1 | [minimal_ddp_flat_benchmarking](#problem-minimal_ddp_flat_benchmarking-2-points) | 2 | 28 | ✅ done; 2 GPU BF16 comparison |
| 2.3.2 | [ddp_overlap_individual_parameters](#problem-ddp_overlap_individual_parameters-5-points) | 5 | 29 | ✅ done; 5 CPU test runs passed |
| 2.3.2 | [ddp_overlap_individual_parameters_benchmarking](#problem-ddp_overlap_individual_parameters_benchmarking-1-point) | 1 | 30 | ✅ timed; Nsight overlap measured; screenshots waived |
| 2.3.3 | [ddp_overlap_bucketed](#problem-ddp_overlap_bucketed-8-points) | 8 | 31 | ✅ done; 5 CPU test runs passed |
| 2.3.3 | [ddp_bucketed_benchmarking](#problem-ddp_bucketed_benchmarking-3-points) | 3 | 31 | ✅ done; 2 GPU BF16 sweep and overhead model |
| 2.4   | [communication_accounting](#problem-communication_accounting-10-points) | 10 | 32 | ✅ calculations done; batch and sharding assumptions stated |
| 3     | [optimizer_state_sharding](#problem-optimizer_state_sharding-15-points) | 15 | 34 | ✅ implemented; CPU tests and 2 GPU NCCL checks passed |
| 3     | [optimizer_state_sharding_accounting](#problem-optimizer_state_sharding_accounting-5-points) | 5 | 34 | ✅ done; 2 GPU BF16 memory/timing comparison |

Hardware used: NVIDIA GeForce RTX 4090 D (24 GB; up to 4 GPUs on one PCIe switch, no NVLink) unless noted; some local runs on an RTX 4080 (16 GB). Model sizes (Table 1), vocab 10,000, batch size 4:

| Size | d_model | d_ff | num_layers | num_heads |
|------|--------:|-----:|-----------:|----------:|
| small | 768 | 3072 | 12 | 12 |
| medium | 1024 | 4096 | 24 | 16 |
| large | 1280 | 5120 | 36 | 20 |
| xl | 1600 | 6400 | 48 | 25 |
| 2.7B | 2560 | 10240 | 32 | 32 |

---

# 1. Assignment Overview: Optimizing Single-GPU Performance

## Problem (benchmarking_script): 4 points

### (a)
> Deliverable: A script that will initialize a basics Transformer model with the given hyperparameters, create a random batch of data, and time forward and backward passes.

**Answer:** [benchmark.py](./benchmark.py)

### (b)
> Time the forward and backward passes for the model sizes described in §1.1.2. Use 5 warmup steps and compute the average and standard deviation of timings over 10 measurement steps. How long does a forward pass take? How about a backward pass? Do you see high variability across measurements, or is the standard deviation small?
>
> Deliverable: A 1-2 sentence response with your timings.

Setup: 1× RTX 4090 D (24 GB), FP32, batch size 4, context length 512, vocab 10,000, 5 warm-up + 10 measured steps, `torch.cuda.synchronize()` after each phase. Backward excludes the optimizer step (`--mode forward_backward`).

| Size | Forward mean (ms) | Forward std (ms) | Backward mean (ms) | Backward std (ms) | Bwd / Fwd | Peak memory (GiB) |
|------|------------------:|-----------------:|-------------------:|------------------:|----------:|------------------:|
| small | 32.47 | 0.83 | 55.48 | 0.06 | 1.71 | 4.06 |
| medium | 84.65 | 0.18 | 164.25 | 0.18 | 1.94 | 10.57 |
| large | 169.09 | 0.23 | 337.05 | 0.46 | 1.99 | 20.27 |
| xl | OOM | | OOM | | | > 23.6 |
| 2.7B | OOM | | OOM | | | > 23.6 |

**Answer:** A forward pass takes 32 / 85 / 169 ms for small / medium / large, and a backward pass takes 55 / 164 / 337 ms. Backward converges to about 2× the forward time as the model grows, which matches backward doing twice the matmul FLOPs. xl and 2.7B run out of memory on a 24 GB GPU in FP32, because their parameters plus gradients alone are 14.9 / 25.4 GiB before any activations. Variability is very small: the standard deviation is below 1 ms (< 3% of the mean) in every configuration, and the largest value (small forward, 0.83 ms) comes from a single 34.8 ms outlier step.

### (c)
> Repeat your analysis without the warm-up steps. How does this affect your results? Why do you think this happens? Also try to run the script with 1 or 2 warm-up steps. Why might the result still be different?
>
> Deliverable: A 2-3 sentence response.

| Warm-up steps (small) | Forward mean ± std (ms) | Backward mean ± std (ms) | First measured step fwd / bwd (ms) |
|----------------------:|------------------------:|-------------------------:|-----------------------------------:|
| 0 | 85.11 ± 166.67 | 65.81 ± 31.87 | 559.45 / 156.50 |
| 1 | 32.81 ± 0.30 | 55.59 ± 0.19 | 33.38 / 56.10 |
| 2 | 32.13 ± 0.83 | 55.63 ± 0.36 | 31.96 / 56.56 |
| 5 | 32.47 ± 0.83 | 55.48 ± 0.06 | 32.26 / 55.39 |

**Answer:** Without warm-up, the first step is much slower: the forward takes 559 ms (about 17× steady state) and the backward 157 ms (about 2.8×). This inflates the mean forward time to 85 ms and its std to 167 ms, so the result is dominated by a single outlier. The first iteration pays one-time costs: lazy CUDA context and module/kernel loading, cuBLAS handle creation and algorithm selection, the caching allocator's first `cudaMalloc` calls, and building the autograd machinery for the first backward. With 1 or 2 warm-up steps the numbers already match the 5-step results within noise on this setup. In general they can still differ, because some costs settle over several iterations (the allocator pool still growing, the GPU ramping clocks up from its idle power state, autotuning or `torch.compile` recompilation), so a few extra warm-up steps are the safer default.

---

## Problem (nsys_profile): 5 points

> Profile your forward pass, backward pass, and optimizer step using nsys with each of the model sizes described in Table 1 and context lengths of 128, 256, 512 and 1024 (note OOMs in your report).

Setup: 1× RTX 4090 D, FP32, batch size 4, Nsight Systems 2024.6.2 (`-t cuda,nvtx`). The system nsys 2023.4 failed to import about a third of the traces ("Wrong event order"). Only the 10 measured steps are captured: [benchmark.py](./benchmark.py) calls `cudaProfilerStart/Stop` around them and nsys runs with `--capture-range=cudaProfilerApi`, so warm-up is excluded. For each config I tried a full training step first, then fell back to forward+backward, then forward-only (`no_grad`) on OOM. Sweep: [scripts/nsys_sweep.sh](./scripts/nsys_sweep.sh). Kernel attribution to NVTX ranges (via each kernel's launch on the CPU): [scripts/nsys_analyze.py](./scripts/nsys_analyze.py).

Mean per-phase time over 10 steps (GPU span of the NVTX range, ms), shown as forward / backward / optimizer:

| Size \ context_length | 128 | 256 | 512 | 1024 |
|------|----:|----:|----:|-----:|
| small | 39.8 / 43.3 / 27.8 | 40.4 / 44.8 / 27.8 | 41.5 / 56.3 / 28.3 | 75.8 / 157.5 / 28.1 |
| medium | 80.2 / 97.0 / 55.8 | 82.3 / 88.9 / 56.8 | 86.2 / 165.6 / 55.1 | 208.7 / OOM / OOM |
| large | 122.0 / 136.1 / 87.6 | 119.4 / 146.8 / 87.8 | 170.6 / 339.1 / OOM | 424.7 / OOM / OOM |
| xl | 159.4 / 180.0 / OOM | 161.8 / 293.2 / OOM | 325.9 / OOM / OOM | 796.1 / OOM / OOM |
| 2.7B | 112.9 / OOM / OOM | 209.4 / OOM / OOM | 444.4 / OOM / OOM | 1030.3 / OOM / OOM |

"OOM" means that phase doesn't fit in 24 GB. When only the optimizer OOMs, forward/backward come from the `forward_backward` run. When backward also OOMs, the forward comes from a `no_grad` inference run.

### (a)
> What is the total time spent on your forward pass? Does it match what we had measured before with the Python standard library?
>
> Deliverable: A 1-2 sentence response.

**Answer:** At context 512 the forward pass takes 41.5 / 86.2 / 170.6 ms for small / medium / large (table above). This matches the Python `timeit` numbers from the same runs within 0.2 ms, since we synchronize at the end of every phase. It also matches the un-profiled benchmark (84.7 / 169.1 ms for medium / large) within about 2%. The exception is small: 41.5 ms under nsys vs. 32.5 ms without. Small is launch-bound, with only 24 ms of kernel time inside a 41 ms forward, so the per-launch overhead of CUDA API tracing shows up directly.

### (b)
> What CUDA kernel takes the most cumulative GPU time during the forward pass? How many times is this kernel invoked during a single forward pass of your model? Is it the same kernel that takes the most runtime when you do both forward and backward passes?
>
> Deliverable: A 1-2 sentence response.

**Answer:** In the forward pass the top kernel is cuBLAS's FP32 SIMT GEMM `ampere_sgemm_128x64_tn`: 57.6% of forward GPU time for medium at context 512. It is invoked 168 times per forward, which is 7 per layer × 24 layers: the Q, K, V and output projections plus the three SwiGLU matrices. Small calls it 84 = 7 × 12 times. For a full training step it is no longer the top kernel. Instead the top kernels are `vectorized_elementwise_kernel` (32% for medium, about 5,000 launches per step, mostly the backward mul/add and the AdamW update) and CUTLASS's `cutlass::Kernel2<cutlass_80_simt_sgemm_...>` (the backward-pass GEMMs; 23% for medium, and the top kernel for xl at 27%).

| medium, ctx 512 | Top kernel | ms / step | calls / step | % of GPU time |
|---|---|---:|---:|---:|
| forward | `ampere_sgemm_128x64_tn` | 46.9 | 168 | 57.6% |
| full training step | `vectorized_elementwise_kernel` | 87.8 | 4996 | 32.4% |
| | `cutlass::Kernel2` (SIMT sgemm) | 62.5 | 242 | 23.1% |
| | `ampere_sgemm_128x64_tn` | 46.9 | 168 | 17.3% |

### (c)
> What other kernels besides matrix multiplies do you see accounting for non-trivial CUDA runtime in the forward pass?
>
> Deliverable: A 1-2 sentence response.

**Answer:** Elementwise kernels make up about 30% of forward GPU time for medium at context 512: `vectorized_elementwise_kernel` 16.6% and `elementwise_kernel` 14.7%. These are the multiplies (SwiGLU gating, RMSNorm scale, attention scale), the residual adds, `exp`/`neg`/`where` for softmax, SiLU and masking, and copies to make tensors contiguous when splitting and merging heads. `reduce_kernel` (the softmax max/sum and the RMSNorm mean) adds about 3.6%. Their share grows with context length, because the attention-score elementwise ops scale as O(seq²): matmuls drop to 45–60% of forward time at context 1024 for small through xl (44.7% for small, 58.8% for xl).

### (d)
> Profile running one complete training step with your implementation of AdamW. How does the fraction of time spent on matrix multiplication change, compared to doing inference (forward pass only)? How about other kernels?
>
> Deliverable: A 1-2 sentence response.

**Answer:** The matmul share of GPU time drops from the forward pass to a full training step:

| Config | Matmul share, forward | Matmul share, full train step |
|---|---:|---:|
| small, ctx 512 | 61.0% | 48.5% |
| medium, ctx 512 | 64.7% | 50.7% |
| large, ctx 256 | 82.3% | 51.8% |

The backward pass roughly doubles the matmul work, but it also adds even more elementwise work: the gradients of every pointwise op and the gradient accumulation. The AdamW step is purely elementwise: about 28 ms of small kernels per step for medium, several per parameter tensor. So elementwise kernels become the single largest category (`vectorized_elementwise_kernel` is about 32% of the step). The optimizer is also launch-bound, taking about 55 ms of wall time for 28 ms of kernels.

### (e)
> Compare the runtime of the softmax operation versus the matrix multiplication operations within the self-attention layer of your model during a forward pass. How does the difference in runtimes compare to the difference in FLOPs?
>
> Deliverable: A 1-2 sentence response.

**Answer:** The two attention matmuls (QKᵀ and PV) cost about 4·B·H·S²·d_head FLOPs per layer. Softmax costs about 5·B·H·S² (max, subtract, exp, sum, divide), so it has about 4·64/5 ≈ 50× fewer FLOPs (d_head = 64). Yet its runtime is comparable to or larger than both matmuls together, and the gap grows with context length:

| Config (forward, ms/step) | QKᵀ | softmax | PV | softmax / (QKᵀ+PV) |
|---|---:|---:|---:|---:|
| medium, ctx 256 | 1.08 | 1.20 | 1.25 | 0.52 |
| medium, ctx 512 | 4.96 | 11.51 | 3.54 | 1.35 |
| medium, ctx 1024 | 21.58 | 56.02 | 11.13 | 1.71 |
| xl, ctx 1024 | 68.44 | 174.50 | 34.59 | 1.69 |

Softmax is memory-bound: each of its elementwise passes reads and writes the whole B·H·S² score tensor from HBM. The matmuls are compute-bound and reuse data from on-chip memory. So FLOPs are a poor predictor of runtime for softmax. This is exactly the cost FlashAttention removes by fusing softmax into the tiled matmuls. The masking `where` adds roughly another 0.3× of the matmul time at context ≥ 512.

---

## Problem (mixed_precision_accumulation): 1 point

> Run the given accumulation code (fp32 / fp16 / mixed sums of 0.01 × 1000) and comment on the (accuracy of the) results.
>
> Deliverable: A 2-3 sentence response.

| Accumulator | Addend | Result |
|-------------|--------|--------|
| float32 | float32 | 10.000134 |
| float16 | float16 | 9.953125 |
| float32 | float16 | 10.002136 |
| float32 | float16 → float32 | 10.002136 |

Script: [scripts/mixed_precision_toy.py](./scripts/mixed_precision_toy.py).

**Answer:** Accumulating in FP32 is nearly exact (10.000134). Accumulating in FP16 drifts to 9.953 (−0.47%): once the sum passes 8, the gap between neighboring FP16 values is 2⁻⁷ ≈ 0.0078, so every `+0.01` is rounded to a multiple of that gap and the rounding errors pile up. Both mixed variants give 10.002136, and that error comes entirely from the FP16 *input*: 0.01 is stored in FP16 as 0.0100021, and 1000 × 0.0100021 = 10.0021. The FP32 accumulation itself adds no error, and adding an FP16 tensor to an FP32 one type-promotes it, so the implicit and explicit casts behave the same. The lesson: low-precision inputs cost only their own representation error, but low-precision accumulators compound rounding error, so reductions and accumulations should stay in FP32.

---

## Problem (benchmarking_mixed_precision): 2 points

### (a)
> For `ToyModel` trained with FP16 autocast (parameters originally FP32), what are the data types of the following?
>
> Deliverable: The data types for each of the components listed above.

| Component | dtype |
|-----------|-------|
| model parameters within the autocast context | `float32` (autocast casts copies for each op; the stored parameters stay FP32) |
| output of `fc1` | `float16` |
| output of `ln` | `float32` (layer_norm is on autocast's FP32 list) |
| predicted logits | `float16` |
| loss | `float32` (cross_entropy is on autocast's FP32 list) |
| gradients | `float32` (gradients match the FP32 parameters) |

Verified by running the toy model under autocast in [scripts/mixed_precision_toy.py](./scripts/mixed_precision_toy.py). BF16 gives the same pattern, with `bfloat16` in place of `float16`.

### (b)
> What parts of layer normalization are sensitive to mixed precision? If we use BF16 instead of FP16, do we still need to treat layer normalization differently? Why or why not?
>
> Deliverable: A 2-3 sentence response.

**Answer:** The sensitive parts are the reductions and the normalization: computing the mean and variance (a sum of x and of x² over the feature dimension), then dividing by √(var + ε). In FP16, x² overflows for |x| > 256 (max 65504). Summing many terms loses precision with only 10 mantissa bits. ε = 1e-5 is below FP16's smallest normal number (6.1e-5), and a tiny variance makes 1/√var blow up. BF16 has FP32's exponent range, so overflow and underflow mostly go away, but it has only 7 mantissa bits (2–3 significant digits). The mean and variance would still be computed too coarsely, so LayerNorm should still run in FP32. PyTorch's autocast does this for BF16 as well: the `ln` output above is FP32 under BF16 autocast too.

### (c)
> Modify your benchmarking script to optionally run the model using mixed precision with BF16. Time the forward and backward passes with and without mixed-precision for each model size. Compare and comment on any trends as model size changes.
>
> Deliverable: A 2-3 sentence response with your timings and commentary.

`benchmark.py --mixed_precision` wraps the forward pass and loss in `torch.autocast("cuda", dtype=torch.bfloat16)`. Setup: RTX 4090 D, batch 4, context 512, 5 warm-up + 10 measured steps, forward + backward without the optimizer.

| Size | FP32 fwd (ms) | BF16 fwd (ms) | FP32 bwd (ms) | BF16 bwd (ms) | Fwd speedup | Bwd speedup | Peak mem FP32 → BF16 (GiB) |
|------|--------------:|--------------:|--------------:|--------------:|---:|---:|---:|
| small | 31.68 | 34.03 | 55.46 | 36.54 | 0.93× | 1.52× | 4.06 → 3.24 |
| medium | 84.40 | 65.81 | 164.57 | 90.20 | 1.28× | 1.82× | 10.57 → 8.43 |
| large | 169.29 | 99.64 | 337.36 | 189.94 | 1.70× | 1.78× | 20.27 → 16.61 |
| xl | OOM | OOM | OOM | OOM | | | |
| 2.7B | OOM | OOM | OOM | OOM | | | |

**Answer:** BF16 autocast speeds up large by 1.7× (forward) and 1.8× (backward), and medium by 1.3× and 1.8×. In FP32 every matmul runs on CUDA cores (`ampere_sgemm`; TF32 is off by default), while BF16 matmuls run on Tensor Cores. The gain grows with model size, because the large matmuls take a larger share of the time. Small's forward pass is actually 7% *slower* in BF16. It is launch-bound (see nsys_profile), so faster matmuls don't help, and autocast adds a cast kernel for each weight. Its backward still speeds up 1.5×. BF16 also lowers peak memory by about 20%, since the saved activations are half size, but xl and 2.7B still OOM: their FP32 weights and gradients alone are 14.9 / 25.4 GiB.

---

## Problem (memory_profiling): 4 points

> Profile the forward pass, backward pass, and optimizer step of the 2.7B model with context lengths of 128, 256 and 512.

### (a)
> Add an option to your profiling script to run the memory profiler. How do your memory timelines look? Can you tell which stage is running based on the peaks you see?
>
> Deliverable: Two images of the "Active memory timeline" (forward only, and full training step), and a 2-3 sentence response.

`benchmark.py --memory_profile <path>` records CUDA memory history from the first step (1 warm-up + 1 measured step) and dumps a snapshot, even if a step runs out of memory. [scripts/memory_analyze.py](./scripts/memory_analyze.py) rebuilds the "Active Memory Timeline" from the snapshot (as a PNG) and lists the largest allocations with their source lines. On a 24 GB RTX 4090 D, a full 2.7B training step cannot fit: FP32 weights + gradients + AdamW state alone are 4 × 12.7 = 50.8 GiB. So the training-step timelines show the 2.7B run up to its OOM, plus a complete step for **medium**, which fits.

![2.7B forward, ctx 512](./figures/mem_2.7B_ctx512_forward.png)
![2.7B training step, ctx 512 (OOM)](./figures/mem_2.7B_ctx512_train.png)
![medium training step, ctx 512](./figures/mem_medium_ctx512_train.png)

**Answer:** Forward only (no grad), the timeline is a flat 12.8 GiB plateau of FP32 weights. Each layer adds a small temporary bump (at most +0.6 GiB at context 512) because its activations are freed immediately, so each step shows up as a band of 32 small teeth, one per layer. In a training step the stages are easy to read off the medium timeline:

- **Forward:** a linear ramp (1.7 → 10.6 GiB in step 0) as each layer saves its activations.
- **Peak:** at the forward/backward boundary.
- **Backward:** a descent to 3.3 GiB of weights + gradients, as activations are freed layer by layer while gradients are allocated.
- **First optimizer step:** a staircase up to 6.5 GiB as AdamW lazily allocates m and v (4 × 1.58 GiB = weights + grads + m + v).
- **`zero_grad(set_to_none=True)`:** a sharp drop to 4.8 GiB.
- **Step 1:** the same ramp starts from this higher floor, so it peaks higher (13.7 GiB).

For 2.7B, the forward ramp alone climbs from 13 to 23 GiB and runs out of memory partway through the first forward pass, after about 12 of the 32 layers judging by the allocation counts. It never reaches backward or the optimizer.

### (b)
> What is the peak memory usage of each context length when doing a forward pass? What about a full training step?
>
> Deliverable: A table with two numbers per context length.

| context_length | 2.7B forward peak (GiB) | 2.7B train step peak (GiB) | medium train step peak (GiB), for reference |
|---------------:|------------------:|---------------------:|---:|
| 128 | 12.90 | OOM (> 23.1 reached; ≥ 50.8 needed) | 6.54 |
| 256 | 13.00 | OOM (> 23.1 reached) | 8.49 |
| 512 | 13.42 | OOM (> 23.0 reached) | 13.73 |

Forward peaks barely depend on context length: weights dominate, and only one layer's activations are alive at a time. Training peaks grow quickly with context length, because all layers' activations, including the O(S²) attention scores, are kept for backward.

### (c)
> Find the peak memory usage of the 2.7B model when using mixed-precision, for both a forward pass and a full optimizer step. Does mixed-precision significantly affect memory usage?
>
> Deliverable: A 2-3 sentence response.

**Answer:** With BF16 autocast at context 512, the 2.7B forward peak *rises* from 13.42 to 19.38 GiB, and the training step still runs out of memory (23.0 GiB reached). For a forward pass, autocast caches a BF16 copy of every FP32 weight (+6.3 GiB) for the whole autocast region, while the per-layer activations it saves are small. For training, BF16 halves the saved activations (the 128 MiB attention-score tensors become 64 MiB), but weights, gradients and AdamW state stay in FP32 (50.8 GiB). So mixed precision doesn't significantly reduce memory for this model: it helps activation-heavy settings (long context, big batch), not parameter-dominated ones. In the medium/large benchmarks above it cut peak memory by about 20%.

### (d)
> At our reference hyperparameters, what is the size of a tensor of activations in the Transformer residual stream, in single-precision? Give this size in MB.
>
> Deliverable: A 1-2 sentence response with your derivation.

**Answer:** One residual-stream activation tensor has shape batch × context × d_model. At batch 4, context 512 and d_model 2560 in FP32 that is 4 × 512 × 2560 × 4 B = 20,971,520 B = **20 MB** (5 MB at context 128 and 10 MB at 256). The model stores at least one such tensor per layer for backward, plus several larger ones inside each block (the 4× wider SwiGLU hidden states and the B·H·S² attention scores).

### (e)
> In memory_viz with reduced "Detail", what is the size of the largest allocations shown? Looking through the stack trace, can you tell where those allocations come from?
>
> Deliverable: A 1-2 sentence response.

**Answer:** In the 2.7B forward pass at context 512, the largest allocations are **128 MiB**. That is exactly one attention-score tensor: B × H × S × S × 4 B = 4 × 32 × 512 × 512 × 4. The stack traces point to `scaled_dot_product_attention` (the QKᵀ einsum, `model.py:428`, and the mask `torch.where`, `:432`) and to the three steps of our softmax (`nn_utils.py:5–7`: subtract max, exp, divide). There are 64 to 128 of each, i.e. 2 to 4 per layer over 32 layers × 2 steps. The next-largest are **80 MiB**: the B × S × d_ff SwiGLU hidden states, from the `Linear` einsum (`model.py:42`) and `silu` (`model.py:549`). At context 128 the S² tensors shrink 16× to 8 MiB, so these FFN tensors (20 MiB) become the largest.

---

## Problem (pytorch_attention): 2 points

> Batch size 8, no head dimension; d_model ∈ {16, 32, 64, 128} × seq_len ∈ {256, 1024, 4096, 8192, 16384}. Time 100 forward passes, measure memory in use before the backward pass starts, and time 100 backward passes. At what size do you get OOM? Do the memory accounting for the smallest OOM config. How does the memory saved for backward change with sequence length? What would you do to eliminate this memory cost?
>
> Deliverable: A table with your timings, your working out for the memory usage, and a 1-2 paragraph response.

Script: [cs336_systems/benchmark_pytorch_attention.py](./cs336_systems/benchmark_pytorch_attention.py). Setup: RTX 4090 D (24 GB), FP32, batch 8, single head, causal mask, 10 warm-up iterations. Forward is timed over 100 `no_grad` passes. Memory is `torch.cuda.memory_allocated()` right after one forward with grad, i.e. inputs plus everything saved for backward. Backward is timed over 100 `out.backward(retain_graph=True)` calls through that graph. Times are per pass.

| d_model | seq_len | forward (ms) | backward (ms) | memory before backward (MiB) | peak during forward (MiB) |
|---:|---:|---:|---:|---:|---:|
| 16 | 256 | 0.220 | 0.476 | 21.0 | 24.7 |
| 16 | 1024 | 0.373 | 1.081 | 83.9 | 146.9 |
| 16 | 4096 | 8.375 | 19.450 | 1066.7 | 2086.7 |
| 16 | 8192 | 32.571 | 75.576 | 4197.1 | 8285.1 |
| 16 | 16384 | OOM | OOM | OOM | OOM |
| 32 | 256 | 0.218 | 0.472 | 21.6 | 25.1 |
| 32 | 1024 | 0.381 | 1.019 | 86.4 | 148.4 |
| 32 | 4096 | 8.412 | 19.514 | 1076.7 | 2092.7 |
| 32 | 8192 | 32.746 | 75.808 | 4217.1 | 8297.1 |
| 32 | 16384 | OOM | OOM | OOM | OOM |
| 64 | 256 | 0.222 | 0.480 | 22.8 | 25.8 |
| 64 | 1024 | 0.387 | 1.034 | 91.4 | 151.4 |
| 64 | 4096 | 8.475 | 19.786 | 1096.7 | 2104.7 |
| 64 | 8192 | 32.918 | 76.136 | 4257.1 | 8321.1 |
| 64 | 16384 | OOM | OOM | OOM | OOM |
| 128 | 256 | 0.219 | 0.493 | 25.3 | 27.3 |
| 128 | 1024 | 0.413 | 1.090 | 101.4 | 157.4 |
| 128 | 4096 | 8.802 | 20.047 | 1136.7 | 2128.7 |
| 128 | 8192 | 34.312 | 77.734 | 4337.1 | 8369.1 |
| 128 | 16384 | OOM | OOM | OOM | OOM |

**Memory accounting.** Every d_model runs out of memory at seq_len = 16384; the smallest such config is d_model = 16. One B × S × S FP32 score matrix there is 8 × 16384² × 4 B = 8 GiB. Our attention computes, in order: `QKᵀ`, `/√d`, `where(mask)`, `x − max`, `exp`, `/ sum`, then `@ V`. Autograd keeps two S × S tensors for backward: the `exp` output (needed by the division) and the softmax probabilities (needed by `@ V`). `where` keeps only the S × S boolean mask (1 B/element, 256 MiB, shared across the batch). Q, K, V and the output are only B·S·d·4 B = 8 MiB each. So:

- **saved for backward** ≈ 2 × 8 GiB + 0.25 GiB + 4 × 8 MiB ≈ **16.3 GiB**;
- **peak during forward** ≈ 4 × 8 GiB = **32 GiB**, since two to three temporaries (scores, scaled/masked scores, x − max) are alive alongside the saved tensors.

That exceeds the 23.6 GiB GPU. The measurements at seq_len = 8192 match this model exactly: one S × S tensor is 2 GiB there, the memory before backward is 4197 MiB ≈ 2 × 2048 MiB + mask (64 MiB) + inputs, and the forward peak is 8285 MiB ≈ 4 × 2048 MiB.

**Answer:** Forward and backward time and the memory saved for backward all grow quadratically with sequence length once S ≥ 4096: each doubling of S costs 3.9× in time and 3.9× in memory (1067 → 4197 MiB). d_model hardly matters (16 → 128 changes memory by about 3%), because the B × S × S score, probability and `exp` tensors dominate, not the B × S × d inputs. Backward is about 2.3× slower than forward, since it has to read the saved S × S tensors and write S × S gradients. To eliminate this memory cost, don't materialize the S × S matrices: compute attention in tiles with an online softmax, save only Q, K, V, O and the per-row logsumexp (O(S·d) memory), and recompute each probability tile during backward. That is FlashAttention-2, implemented below. At S = 16384, d = 16, the only extra saved tensor would be the 0.5 MiB logsumexp (B × S floats) instead of about 16 GiB.

---

## Problem (torch_compile): 2 points

### (a)
> Extend your attention benchmarking script to include a compiled version of your PyTorch attention, and compare its performance to the uncompiled version with the same configuration as pytorch_attention.
>
> Deliverable: A table comparing forward and backward timings for compiled vs. uncompiled attention.

`benchmark_pytorch_attention.py --compile` adds `torch.compile(scaled_dot_product_attention)`, with the same configs and protocol as above (per-pass ms; both the grad and no-grad paths are warmed up, and shapes are compiled as static).

| d_model | seq_len | Fwd eager (ms) | Fwd compiled (ms) | Bwd eager (ms) | Bwd compiled (ms) | Fwd / bwd speedup | Peak in forward, eager → compiled (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 256 | 0.220 | 0.097 | 0.476 | 0.253 | 2.3× / 1.9× | 24.7 → 21.0 |
| 16 | 1024 | 0.373 | 0.164 | 1.081 | 0.585 | 2.3× / 1.8× | 146.9 → 83.9 |
| 16 | 4096 | 8.375 | 2.859 | 19.450 | 8.284 | 2.9× / 2.3× | 2086.7 → 1066.8 |
| 16 | 8192 | 32.571 | 10.640 | 75.576 | 30.941 | 3.1× / 2.4× | 8285.1 → 4197.3 |
| 32 | 256 | 0.218 | 0.094 | 0.472 | 0.254 | 2.3× / 1.9× | 25.1 → 21.6 |
| 32 | 1024 | 0.381 | 0.170 | 1.019 | 0.591 | 2.2× / 1.7× | 148.4 → 86.4 |
| 32 | 4096 | 8.412 | 2.889 | 19.514 | 8.348 | 2.9× / 2.3× | 2092.7 → 1076.8 |
| 32 | 8192 | 32.746 | 10.808 | 75.808 | 31.164 | 3.0× / 2.4× | 8297.1 → 4217.3 |
| 64 | 256 | 0.222 | 0.096 | 0.480 | 0.254 | 2.3× / 1.9× | 25.8 → 22.8 |
| 64 | 1024 | 0.387 | 0.182 | 1.034 | 0.616 | 2.1× / 1.7× | 151.4 → 91.4 |
| 64 | 4096 | 8.475 | 2.958 | 19.786 | 8.469 | 2.9× / 2.3× | 2104.7 → 1096.8 |
| 64 | 8192 | 32.918 | 10.960 | 76.136 | 31.505 | 3.0× / 2.4× | 8321.1 → 4257.3 |
| 128 | 256 | 0.219 | 0.095 | 0.493 | 0.254 | 2.3× / 1.9× | 27.3 → 25.3 |
| 128 | 1024 | 0.413 | 0.207 | 1.090 | 0.677 | 2.0× / 1.6× | 157.4 → 101.4 |
| 128 | 4096 | 8.802 | 3.288 | 20.047 | 8.871 | 2.7× / 2.3× | 2128.7 → 1136.8 |
| 128 | 8192 | 34.312 | 12.314 | 77.734 | 33.015 | 2.8× / 2.4× | 8369.1 → 4337.3 |

Both versions OOM at seq_len = 16384.

**Answer:** The compiled version is 2–3× faster in forward and about 2.4× faster in backward at long sequences. Inductor fuses scale, mask, max, subtract, exp, sum and divide into one or two Triton kernels, so each S × S tensor makes far fewer round trips through HBM. It also halves the forward peak memory, because the temporaries are never materialized. Compilation does *not* reduce the memory saved for backward (identical, about 2 × B·S² floats), and it still runs out of memory at 16384. torch.compile fuses the elementwise work but doesn't restructure the algorithm the way FlashAttention's tiling does.

### (b)
> Compile your entire Transformer model in your end-to-end benchmarking script. How does the performance of the forward pass change? What about the combined forward and backward passes and optimizer steps?
>
> Deliverable: A table comparing your vanilla and compiled Transformer model.

`benchmark.py --compile` applies `torch.compile(model)`. The model's NVTX ranges are stubbed out first, because they caused graph breaks. I also replaced the deprecated `einx.rearrange` with `einx.id` in `model.py`, since its `warnings.warn` broke the graph in every layer. Setup: RTX 4090 D, FP32, batch 4, context 512, 5 warm-up (including compilation) + 10 measured steps.

| Size | Fwd only, vanilla (ms) | Fwd only, compiled (ms) | Fwd+bwd+opt vanilla (ms) | Fwd+bwd+opt compiled (ms) | Speedup (fwd / full step) |
|------|-----------------:|------------------:|-------------------------:|--------------------------:|---:|
| small | 27.81 | 18.91 | 104.91 (31.4 + 55.9 + 17.7) | 78.82 (20.0 + 40.2 + 18.7) | 1.47× / 1.33× |
| medium | 83.78 | 63.37 | 284.12 (84.0 + 164.7 + 35.4) | 217.48 (64.2 + 118.5 + 34.8) | 1.32× / 1.31× |
| large | 167.55 | 127.92 | OOM; fwd+bwd 506.70 | OOM; fwd+bwd 379.10 | 1.31× / 1.34× (fwd+bwd) |
| xl | OOM (fwd+bwd) | | | | |
| 2.7B | OOM (fwd+bwd) | | | | |

**Answer:** Compiling the whole model makes the forward pass 1.3–1.5× faster and forward+backward about 1.35× faster. Inductor fuses the chains of elementwise ops (RMSNorm, SwiGLU, RoPE, residual adds, softmax) into a few Triton kernels, which removes most of the memory traffic and kernel launches. Small benefits most, since it is the most launch-bound. The matmuls themselves don't change. The AdamW step is not compiled, so its time stays the same (about 18 and 35 ms). Fusion also cuts peak memory in forward+backward (medium 10.57 → 8.93 GiB, large 20.27 → 17.04 GiB), because fewer intermediates are saved for backward.

---

## Problem (flash_forward): 15 points

### (a)
> Pure PyTorch (no Triton) `autograd.Function` implementing the FlashAttention-2 forward pass (tiles ≥ 16×16), returning O and saving L, Q, K, V, O.
>
> Deliverable: Implement `adapters.get_flashattention_autograd_function_pytorch`; pass `uv run pytest -k test_flash_forward_pass_pytorch`.

**Answer:** [`FlashAttentionPytorch.forward`](cs336_systems/flash_attention.py) uses 32×32 query/key tiles and online softmax, saving L, Q, K, V, O. The assignment's PyTorch forward test passes.

### (b)
> Triton kernel for the FlashAttention-2 forward pass (Algorithm 1), launch grid `(T_q, batch_size)`, wrapped in an `autograd.Function`.
>
> Deliverable: Implement `adapters.get_flashattention_autograd_function_triton`; pass `uv run pytest -k test_flash_forward_pass_triton`.

**Answer:** [`FlashAttentionTriton.forward`](cs336_systems/flash_attention.py) launches `flash_fwd_kernel` on `(ceil(N_Q / 32), B)`. The assignment's `(B, N, D)` inputs use `H=1` and zero head strides. Both causal and noncausal GPU forward tests pass.

### (c)
> Add an `is_causal` flag (default `False`) with in-kernel causal masking (`-1e6` on masked elements), saved as `ctx.is_causal`.
>
> Deliverable: An additional flag for the Triton `autograd.Function` implementing causal masking.

**Answer:** Both wrappers save `ctx.is_causal`. The Triton kernel masks future keys with `-inf` (exactly zero probability), and stops before key tiles wholly beyond the query tile. The compiled PyTorch backward reapplies the same causal mask before reconstructing probabilities.

---

## Problem (flash_backward): 5 points

> Implement the backward pass (Eq. 13–19) using PyTorch + `torch.compile`, computing and using the D vector, returning dQ, dK, dV.
>
> Deliverable: Pass `uv run pytest -k test_flash_backward`.

**Answer:** The two wrappers share `FlashAttentionPytorch.backward`, decorated with `torch.compile`. It reconstructs P from Q, K and L, computes the per-query vector `rowsum(O * dO)`, and returns dQ, dK, dV, None. Explicit casts on the P/dS matrix operands keep BF16 matmuls type-consistent; without them, the compiler failed on uneven sequence lengths even though the supplied tests passed. This backward materializes full attention matrices and is not the optional tiled Triton backward.

Validation on the RTX 4080: `uv run pytest tests/test_attention.py tests/test_flash_benchmark_correctness.py -q` → **22 passed**. The six supplied tests cover PyTorch and Triton forward/backward; sixteen additional causal GPU cases compare O, L and all input gradients with float32 autograd at all four head dimensions, FP32/BF16, and lengths 128/128 and 37/53. Tolerances are `rtol=atol=1e-2` for FP32 and `2e-2` for BF16. See [test output](results/flash_attention/correctness.txt). This checks representative shapes, not every length in the performance sweep.

---

## Problem (flash_benchmarking): 5 points

> Using `triton.testing.do_bench`, compare your (partially) Triton FlashAttention-2 to regular PyTorch attention: forward, backward, and end-to-end latencies. Batch size 1, causal masking; seq_len powers of 2 from 128 to 65536; d powers of 2 from 16 to 128; precisions bfloat16 and float32.
>
> Deliverable: A table of results (forward, backward, end-to-end latencies).

**Answer:** Completed the full **80-configuration local sweep**, with **416 successful timings, 64 actual CUDA OOM outcomes, and no other errors** across 480 implementation/phase measurements. Run: 2026-12-09 17:56:49–18:00:15 Asia/Singapore. Hardware: **NVIDIA GeForce RTX 4080, 16 GB**, PyTorch 2.6.0+cu124, Triton 3.2.0, CUDA 12.4. The handout requests an H100; these are explicitly local RTX 4080 results, and an H100 rerun remains outstanding.

Reproduce from the repository root:

```bash
uv run pytest tests/test_attention.py tests/test_flash_benchmark_correctness.py -q
uv run python -m cs336_systems.benchmark_flash_attention
```

For a short check of all six timings in both dtypes:

```bash
uv run python -m cs336_systems.benchmark_flash_attention --quick --output results/flash_attention/smoke.csv
```

Implementation: [benchmark script](cs336_systems/benchmark_flash_attention.py). Evidence: [raw CSV, including OOM messages](results/flash_attention/benchmark.csv), [environment, timestamps and source SHA-256 hashes](results/flash_attention/benchmark.json), [driver/GPU information](results/flash_attention/hardware.csv), [run output](results/flash_attention/run.txt), and [22 passing correctness tests](results/flash_attention/correctness.txt).

Measurement method:

- All inputs and upstream gradients are generated before timing, with seed 0, batch size 1, causal masking and gradients enabled. The regular attention baseline is the existing eager `cs336_basics.model.scaled_dot_product_attention`; its causal mask is also created before timing. The Flash path uses the 32×32 Triton forward and shared compiled PyTorch backward, not a Triton backward kernel.
- Every operation is executed and synchronized before timing to exclude initial compilation. `do_bench` reports the median with 25 ms warmup and a 100 ms repetition budget, using CUDA events and its normal L2-cache clearing. Very slow cases can have only one measured repetition. These are one-run measurements, not confidence intervals.
- Forward includes building the autograd context. Backward-only prepares its output graph outside timing and uses `autograd.grad(..., retain_graph=True)` to repeat only backward. Buffer donation is disabled for this retained-graph measurement. Combined timing creates a fresh forward graph and calculates gradients each time; it is measured independently rather than added from the other columns. No optimizer step or accumulation into `.grad` is included.
- The compile-cache limit is raised for the 80 shape/dtype specializations. The completed run recorded **80 compiled graphs and zero graph breaks**, without hitting the default eight-specialization fallback.
- PyTorch float32 matmul precision is explicitly `highest`. The existing Triton FP32 `tl.dot` uses its default TF32 mode on this GPU. Thus the FP32 speedups compare the current implementations under different internal multiply precision; they are **not equal-precision IEEE-FP32 speedup claims**. BF16 is measured separately. Representative output/gradient accuracy is checked against float32 autograd at the tolerances documented above; the entire large-length sweep is not a numerical validation suite.
- Each phase is attempted independently. `OOM` means allocation failed during that phase's setup, warmup or timing; no latency is fabricated. Cleanup runs between attempts. These are observed limits with the default CUDA allocator, including fragmentation, not universal hardware capacity bounds. CSV peak memory includes setup-resident tensors and `do_bench` scratch/cache allocations.

For `N=4096, D=64`, combined FP32 time was 4.6991 ms for regular attention versus 1.1837 ms for Flash (3.97×). BF16 was 1.7531 versus 0.6769 ms (2.59×). At longer lengths, the dense compiled backward dominates Flash's total time; the forward's memory savings do not remove backward's quadratic tensors.

Observed OOM boundaries were the same across the four tested head dimensions:

| dtype | implementation | Forward OOM lengths | Backward OOM lengths | Combined OOM lengths |
|---|---|---|---|---|
| float32 | Regular PyTorch | 32768, 65536 | 32768, 65536 | 32768, 65536 |
| float32 | Triton forward + compiled backward | None | 65536 | 32768, 65536 |
| bfloat16 | Regular PyTorch | 65536 | 32768, 65536 | 32768, 65536 |
| bfloat16 | Triton forward + compiled backward | None | 65536 | 65536 |

In particular, FP32 Flash backward-only fits at 32768 while combined execution OOMs. The raw combined error reports substantial reserved-but-unallocated memory; different allocation lifetimes and fragmentation matter. This is why the combined column is tested rather than inferred from the separate phases.

All table entries below are **milliseconds**. OOM rows are preserved.

### float32

| seq_len | d | Torch fwd | Flash fwd | Torch bwd | Flash bwd | Torch combined | Flash combined |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 16 | 0.0317 | 0.0082 | 0.0543 | 0.0349 | 0.0727 | 0.0399 |
| 128 | 32 | 0.0287 | 0.0092 | 0.0522 | 0.0360 | 0.0768 | 0.0420 |
| 128 | 64 | 0.0290 | 0.0113 | 0.0532 | 0.0358 | 0.0768 | 0.0440 |
| 128 | 128 | 0.0287 | 0.0133 | 0.0481 | 0.0288 | 0.0696 | 0.0379 |
| 256 | 16 | 0.0297 | 0.0102 | 0.0553 | 0.0348 | 0.0778 | 0.0420 |
| 256 | 32 | 0.0297 | 0.0120 | 0.0539 | 0.0338 | 0.0761 | 0.0414 |
| 256 | 64 | 0.0297 | 0.0154 | 0.0532 | 0.0328 | 0.0748 | 0.0430 |
| 256 | 128 | 0.0328 | 0.0184 | 0.0553 | 0.0369 | 0.0806 | 0.0492 |
| 512 | 16 | 0.0604 | 0.0143 | 0.0932 | 0.0850 | 0.1404 | 0.0964 |
| 512 | 32 | 0.0369 | 0.0172 | 0.0676 | 0.0348 | 0.0911 | 0.0481 |
| 512 | 64 | 0.0399 | 0.0236 | 0.0728 | 0.0407 | 0.0973 | 0.0584 |
| 512 | 128 | 0.0447 | 0.0297 | 0.0788 | 0.0522 | 0.1106 | 0.0758 |
| 1024 | 16 | 0.0676 | 0.0225 | 0.1233 | 0.0604 | 0.1548 | 0.0751 |
| 1024 | 32 | 0.0696 | 0.0274 | 0.1260 | 0.0666 | 0.1588 | 0.0881 |
| 1024 | 64 | 0.0748 | 0.0410 | 0.1398 | 0.0799 | 0.1752 | 0.1147 |
| 1024 | 128 | 0.0818 | 0.0522 | 0.1559 | 0.1079 | 0.2065 | 0.1526 |
| 2048 | 16 | 0.2097 | 0.0379 | 0.4598 | 0.2376 | 0.5765 | 0.2694 |
| 2048 | 32 | 0.2116 | 0.0481 | 0.4628 | 0.2396 | 0.5827 | 0.2796 |
| 2048 | 64 | 0.2210 | 0.0748 | 0.4757 | 0.2679 | 0.6229 | 0.3338 |
| 2048 | 128 | 0.2374 | 0.0973 | 0.5181 | 0.3144 | 0.6973 | 0.3994 |
| 4096 | 16 | 1.3281 | 0.0778 | 3.3857 | 1.0097 | 4.7483 | 1.0782 |
| 4096 | 32 | 1.3332 | 0.1044 | 3.5564 | 1.0086 | 4.7964 | 1.1000 |
| 4096 | 64 | 1.3433 | 0.1567 | 3.4314 | 1.0476 | 4.6991 | 1.1837 |
| 4096 | 128 | 1.4049 | 0.2550 | 3.5830 | 1.2093 | 5.1220 | 1.4561 |
| 8192 | 16 | 6.4686 | 0.1884 | 14.6330 | 4.1359 | 20.2871 | 4.1789 |
| 8192 | 32 | 6.2208 | 0.2785 | 14.6412 | 3.9803 | 20.7312 | 4.3809 |
| 8192 | 64 | 6.2771 | 0.4731 | 14.2908 | 4.0438 | 20.7739 | 4.4984 |
| 8192 | 128 | 6.5178 | 0.7813 | 14.5580 | 4.6479 | 21.4837 | 5.5788 |
| 16384 | 16 | 25.0266 | 0.6482 | 56.5330 | 16.0369 | 83.5706 | 17.1643 |
| 16384 | 32 | 25.1604 | 0.9946 | 57.5693 | 16.2970 | 83.5389 | 17.2308 |
| 16384 | 64 | 25.0634 | 1.4779 | 57.3860 | 16.9769 | 82.3060 | 18.7986 |
| 16384 | 128 | 26.4120 | 2.7126 | 60.5164 | 19.4980 | 87.0758 | 22.2106 |
| 32768 | 16 | OOM | 1.9821 | OOM | 65.7213 | OOM | OOM |
| 32768 | 32 | OOM | 3.3411 | OOM | 66.0789 | OOM | OOM |
| 32768 | 64 | OOM | 5.3359 | OOM | 66.4854 | OOM | OOM |
| 32768 | 128 | OOM | 10.2922 | OOM | 74.8278 | OOM | OOM |
| 65536 | 16 | OOM | 7.4342 | OOM | OOM | OOM | OOM |
| 65536 | 32 | OOM | 12.8061 | OOM | OOM | OOM | OOM |
| 65536 | 64 | OOM | 20.0694 | OOM | OOM | OOM | OOM |
| 65536 | 128 | OOM | 39.5121 | OOM | OOM | OOM | OOM |

### bfloat16

| seq_len | d | Torch fwd | Flash fwd | Torch bwd | Flash bwd | Torch combined | Flash combined |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 16 | 0.0246 | 0.0082 | 0.0420 | 0.0196 | 0.0614 | 0.0246 |
| 128 | 32 | 0.0246 | 0.0082 | 0.0422 | 0.0198 | 0.0614 | 0.0255 |
| 128 | 64 | 0.0255 | 0.0092 | 0.0430 | 0.0205 | 0.0622 | 0.0266 |
| 128 | 128 | 0.0258 | 0.0113 | 0.0430 | 0.0195 | 0.0635 | 0.0276 |
| 256 | 16 | 0.0266 | 0.0092 | 0.0478 | 0.0225 | 0.0667 | 0.0287 |
| 256 | 32 | 0.0268 | 0.0102 | 0.0471 | 0.0225 | 0.0672 | 0.0287 |
| 256 | 64 | 0.0276 | 0.0123 | 0.0481 | 0.0236 | 0.0676 | 0.0317 |
| 256 | 128 | 0.0276 | 0.0154 | 0.0481 | 0.0246 | 0.0686 | 0.0358 |
| 512 | 16 | 0.0379 | 0.0113 | 0.0655 | 0.0358 | 0.0911 | 0.0430 |
| 512 | 32 | 0.0348 | 0.0133 | 0.0614 | 0.0287 | 0.0838 | 0.0379 |
| 512 | 64 | 0.0358 | 0.0174 | 0.0627 | 0.0317 | 0.0860 | 0.0440 |
| 512 | 128 | 0.0379 | 0.0225 | 0.0625 | 0.0338 | 0.0891 | 0.0522 |
| 1024 | 16 | 0.0573 | 0.0164 | 0.1026 | 0.0461 | 0.1321 | 0.0573 |
| 1024 | 32 | 0.0573 | 0.0195 | 0.1044 | 0.0508 | 0.1362 | 0.0656 |
| 1024 | 64 | 0.0584 | 0.0280 | 0.0993 | 0.0543 | 0.1381 | 0.0768 |
| 1024 | 128 | 0.0604 | 0.0389 | 0.1018 | 0.0594 | 0.1423 | 0.0911 |
| 2048 | 16 | 0.1266 | 0.0276 | 0.2220 | 0.1178 | 0.2990 | 0.1382 |
| 2048 | 32 | 0.1321 | 0.0340 | 0.2386 | 0.1608 | 0.3082 | 0.1782 |
| 2048 | 64 | 0.1362 | 0.0500 | 0.2410 | 0.1536 | 0.3154 | 0.2025 |
| 2048 | 128 | 0.1444 | 0.0707 | 0.2469 | 0.1700 | 0.3375 | 0.2334 |
| 4096 | 16 | 0.5131 | 0.0540 | 1.3261 | 0.5929 | 1.7879 | 0.6349 |
| 4096 | 32 | 0.5130 | 0.0686 | 1.3137 | 0.5953 | 1.7777 | 0.6574 |
| 4096 | 64 | 0.5079 | 0.1014 | 1.3036 | 0.5878 | 1.7531 | 0.6769 |
| 4096 | 128 | 0.5510 | 0.1483 | 1.3476 | 0.6113 | 1.8545 | 0.7311 |
| 8192 | 16 | 3.3976 | 0.1311 | 7.4356 | 2.2456 | 10.7089 | 2.3600 |
| 8192 | 32 | 3.3823 | 0.1690 | 7.5055 | 2.4084 | 10.5032 | 2.3982 |
| 8192 | 64 | 3.2644 | 0.2386 | 7.3740 | 2.2661 | 10.4772 | 2.4678 |
| 8192 | 128 | 3.2522 | 0.4383 | 7.4271 | 2.3101 | 10.8595 | 2.6911 |
| 16384 | 16 | 13.0181 | 0.4160 | 29.6602 | 9.0798 | 41.7772 | 9.1784 |
| 16384 | 32 | 13.1605 | 0.6144 | 29.0294 | 9.2221 | 42.7319 | 9.5293 |
| 16384 | 64 | 13.0222 | 0.7844 | 30.0173 | 9.0706 | 42.8735 | 9.7956 |
| 16384 | 128 | 13.2680 | 1.3599 | 29.9489 | 9.0706 | 42.0956 | 10.3529 |
| 32768 | 16 | 52.0837 | 1.3660 | OOM | 36.0899 | OOM | 36.9234 |
| 32768 | 32 | 51.7499 | 1.8637 | OOM | 35.6868 | OOM | 36.5752 |
| 32768 | 64 | 52.6141 | 2.7054 | OOM | 34.9860 | OOM | 37.9546 |
| 32768 | 128 | 52.8138 | 5.0394 | OOM | 35.9782 | OOM | 41.0450 |
| 65536 | 16 | OOM | 5.3268 | OOM | OOM | OOM | OOM |
| 65536 | 32 | OOM | 7.1066 | OOM | OOM | OOM | OOM |
| 65536 | 64 | OOM | 9.2766 | OOM | OOM | OOM | OOM |
| 65536 | 128 | OOM | 18.6665 | OOM | OOM | OOM | OOM |

---

# 2. Distributed Data Parallel Training

## Problem (distributed_communication_single_node): 5 points

> Benchmark all-reduce in the single-node multi-process setup. Vary backend + device (Gloo + CPU, NCCL + GPU), data size (1MB, 10MB, 100MB, 1GB float32), and number of processes (2, 4, 6).
>
> Deliverable: Plot(s) and/or table(s) comparing the settings, with 2-3 sentences of commentary.

Measured on 2026-12-10 using the remote server's Intel Xeon Gold 6330 CPUs and RTX 4090 D GPUs 0–3 (PCIe, no NVLink), with PyTorch 2.6.0+cu124 and NCCL 2.21.5. Each configuration uses float32 zeros, 10 warmup calls and 100 timed calls; the table reports mean per-call wall-clock latency averaged across ranks. CUDA is synchronized before and after the timed loop, and process-group setup and timing collection are excluded. Sizes are decimal bytes; `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.

| Backend | Device | World size | 1 MB (ms) | 10 MB (ms) | 100 MB (ms) | 1 GB (ms) |
|---------|--------|-----------:|----------:|-----------:|------------:|----------:|
| gloo | CPU | 2 | 0.446 | 3.155 | 50.036 | 534.466 |
| gloo | CPU | 4 | 0.742 | 5.246 | 73.791 | 768.560 |
| gloo | CPU | 6 | 1.488 | 7.220 | 85.693 | 875.124 |
| nccl | GPU | 2 | 0.152 | 1.372 | 13.484 | 131.171 |
| nccl | GPU | 4 | 0.357 | 3.425 | 34.067 | 339.417 |
| nccl | GPU | 6 | Skipped | Skipped | Skipped | Skipped |

**Answer:** Latency increases with tensor size and process count for both backends in this sweep. NCCL is faster than Gloo for every matching configuration; at 1 GB it is approximately 4.07× faster with two processes and 2.26× faster with four. Four-GPU NCCL takes 2.59× as long as two-GPU NCCL at 1 GB, so adding ranks increases communication cost on this setup.

All 20 available configurations completed with exit code 0. Six-GPU NCCL was skipped because only GPUs 0–3 were available for this task; GPUs 4–7 were occupied by other jobs. This is one sweep on a shared server, without repeated independent runs or error bars.

Artifacts: [CSV](results/distributed_communication/20261210-154647-remote/results.csv), [raw output](results/distributed_communication/20261210-154647-remote/run.txt), [environment and command](results/distributed_communication/20261210-154647-remote/environment.json), [measured source](results/distributed_communication/20261210-154647-remote/source.py), [CPU details](results/distributed_communication/20261210-154647-remote/cpu.txt), [GPU topology before](results/distributed_communication/20261210-154647-remote/hardware-before.txt), and [GPU status after](results/distributed_communication/20261210-154647-remote/hardware-after.txt).

---

## Problem (naive_ddp): 5 points

> Write a script to naively perform DDP by all-reducing individual parameter gradients after the backward pass. Verify correctness by training a toy model and checking that weights match single-process training.
>
> Deliverable: The script and verification.

**Answer:** [naive_ddp.py](cs336_systems/naive_ddp.py) implements per-parameter gradient averaging after backward and before the optimizer step using `dist.all_reduce(..., op=dist.ReduceOp.SUM)` followed by division by the world size.

Verified locally on 2026-12-10 with two Gloo/CPU processes. Both ranks start from the same seeded `Linear(10, 20) → ReLU → Linear(20, 5)` model and identical random global data. The global batch of 20 examples is split into disjoint batches of 10; each rank uses mean MSE loss and SGD with learning rate 0.1. Each rank also trains an independent reference model from identical initial weights on the full global batch.

After each of five training steps, every parameter on both ranks passed `torch.testing.assert_close()` against its reference parameter using the default tolerances. The script exited with code 0. The reference loss decreased from 1.0296 to 0.9405; equality of model weights, rather than local losses, is the correctness check.

Reproduce from the assignment directory:

```bash
uv run python -m cs336_systems.naive_ddp
```

Validation used `.venv/bin/python -m cs336_systems.naive_ddp` with a 30-second timeout. GPU execution and XL-model performance are not covered by this check; those remain for `naive_ddp_benchmarking`.

---

## Problem (naive_ddp_benchmarking): 3 points

> Benchmark your LM trained with naive DDP. Measure total time per training step and the proportion of time spent communicating gradients (1 node × 2 GPUs, XL model).
>
> Deliverable: A description of your benchmarking setup, along with the measured time per training iteration and time spent communicating gradients.

| Setting | Time / iter (ms) | Comm time (ms) | Comm fraction |
|---------|-----------------:|---------------:|--------------:|
| naive DDP (per-parameter all-reduce, BF16) | 909.441 | 557.529 | 61.3% |

**Answer:** [benchmark_naive_ddp.py](cs336_systems/benchmark_naive_ddp.py) was run on 2026-12-10 with two RTX 4090 D GPUs (remote GPUs 0 and 1, PCIe without NVLink), PyTorch 2.6.0+cu124, CUDA 12.4, and NCCL 2.21.5. The XL model uses 48 layers, `d_model=1600`, `d_ff=6400`, 25 heads, vocabulary size 10,000, context length 512, and 1,998,235,200 parameters. Global batch size is 4 (2 examples per rank), with identical initial weights and rank-specific random token batches reused across iterations. The model parameters, gradients, and AdamW moments use BF16; AdamW uses the implementation's defaults (`lr=0.001`, betas `(0.9, 0.999)`, epsilon `1e-8`, weight decay `0.01`).

The benchmark performs 5 warmup steps and 10 measured steps, with `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. Total step time includes gradient clearing, forward, loss, backward, gradient averaging, and the optimizer step. CUDA synchronization brackets the gradient-averaging interval and completes the optimizer work before stopping the total timer. Communication time includes per-parameter SUM all-reduces, division by world size, and synchronization/waiting. Timings are gathered after measurement; for each metric, the maximum rank duration per iteration is averaged over the 10 iterations. Gradient communication accounts for 61.3% of the measured step time, providing the baseline for the flattened-gradient comparison.

The original FP32 run exhausted GPU memory during the warmup optimizer step and produced no timings. FP32 parameters, gradients, and two Adam moments alone require approximately 29.78 GiB per GPU, exceeding the available memory; BF16 reduces that storage to approximately 14.89 GiB. The BF16 run completed with exit code 0 and released both GPUs. This is a single timing run on a shared server; numerical correctness and convergence of BF16 XL training were not checked, and these timings should be compared against runs using the same precision and configuration.

Reproduce on the remote server from the assignment directory:

```bash
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 .venv/bin/python -m cs336_systems.benchmark_naive_ddp
```

Artifacts: [BF16 summary](results/naive_ddp/20261210-094604-remote-bf16/results.json), [BF16 raw output](results/naive_ddp/20261210-094604-remote-bf16/run.txt), [environment and source hashes](results/naive_ddp/20261210-094604-remote-bf16/environment.json), [measured source](results/naive_ddp/20261210-094604-remote-bf16/benchmark_naive_ddp.py), and [FP32 OOM log](results/naive_ddp/20261210-093904-remote/run.txt).

---

## Problem (minimal_ddp_flat_benchmarking): 2 points

> Communicate a single flattened tensor of all gradients and compare against per-parameter all-reduce (1 node × 2 GPUs, XL model).
>
> Deliverable: Time per iteration and communication time with a single batched all-reduce; 1-2 sentences comparing batched vs. individual.

| Setting | Time / iter (ms) | Comm time (ms) |
|---------|-----------------:|---------------:|
| per-parameter all-reduce (BF16, expandable allocator) | 897.804 | 546.040 |
| flattened single all-reduce (BF16, expandable allocator) | 918.199 | 570.077 |

**Answer:** In this paired comparison, flattening increased step time by 2.3% and gradient-synchronization time by 4.4%, so it did not improve performance on these GPUs. The flattened helper's timed region includes allocation/concatenation, one SUM all-reduce, division, and copying values back; these measurements do not isolate the cost of packing/copying from communication or establish statistical significance.

Measured on 2026-12-10 using the same two RTX 4090 D GPUs (0 and 1), XL model, BF16 parameters/gradients/Adam moments, global batch 4, context length 512, AdamW defaults, 5 warmup steps, and 10 measured steps as the naive DDP baseline. Both runs set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1`. Each metric is the mean over iterations of the maximum rank duration. Communication fractions were 60.8% for per-parameter reduction and 62.1% for flattened reduction. The per-parameter baseline was rerun with the matching allocator setting; its earlier default-allocator result remains recorded in the preceding section.

The first flattened attempt with the default allocator failed during warmup when `torch.cat()` requested a 3.72 GiB gradient buffer (15.06 GiB allocated by PyTorch and 6.28 GiB reserved but unallocated at failure). Enabling expandable segments allowed both versions to complete with exit code 0 without changing their training code, and GPU memory was released afterward. Before benchmarking, a temporary two-process Gloo/CPU test substituted the flattened helper into the toy training check: every parameter matched the full-batch reference after all five steps, with exactly one all-reduce per step. BF16 XL numerical correctness was not checked; these are single runs on a shared server.

Run the current flattened version from the assignment directory:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 .venv/bin/python -m cs336_systems.benchmark_naive_ddp
```

Artifacts: [comparison](results/naive_ddp/20261210-101740-expandable-comparison/comparison.json), [flattened output](results/naive_ddp/20261210-101740-expandable-comparison/flat/run.txt), [flattened environment](results/naive_ddp/20261210-101740-expandable-comparison/flat/environment.json), [flattened source](results/naive_ddp/20261210-101740-expandable-comparison/flat/benchmark_naive_ddp.py), [per-parameter output](results/naive_ddp/20261210-101740-expandable-comparison/per_parameter/run.txt), [per-parameter environment](results/naive_ddp/20261210-101740-expandable-comparison/per_parameter/environment.json), [per-parameter source](results/naive_ddp/20261210-101740-expandable-comparison/per_parameter/benchmark_naive_ddp.py), and [default-allocator OOM](results/naive_ddp/20261210-101544-remote-flat-bf16/run.txt).

---

## Problem (ddp_overlap_individual_parameters): 5 points

> Implement a DDP container class that broadcasts weights at init and overlaps per-parameter gradient all-reduce with the backward pass (`__init__`, `forward`, `finish_gradient_synchronization`).
>
> Deliverable: Implement `adapters.get_ddp_individual_parameters` (and optionally `adapters.ddp_individual_parameters_on_after_backward`); pass `uv run pytest tests/test_ddp_individual_parameters.py` (run ~5 times).

**Answer:** [DDPIndividualParameters](cs336_systems/ddp_individual_parameters.py) broadcasts parameters from rank 0 and registers a post-accumulation gradient hook for each trainable parameter. Each hook launches an asynchronous SUM all-reduce and saves its work handle and gradient. Before the optimizer step, `finish_gradient_synchronization()` waits for pending reductions, divides gradients by world size, and clears the pending list. Both assignment adapters are connected to this implementation.

On 2026-12-10, `.venv/bin/python -m pytest tests/test_ddp_individual_parameters.py -q` passed five consecutive runs: 2 tests per run, 10/10 cases total. The two-process Gloo/CPU tests cover the ordinary toy model and the model with tied weights, including initial parameter synchronization and agreement with single-process training. These tests establish correctness for those models; GPU performance and actual compute/communication overlap require the benchmark and profiler below.

---

## Problem (ddp_overlap_individual_parameters_benchmarking): 1 point

### (a)
> Benchmark overlapped per-parameter DDP vs. naive per-parameter and flattened DDP (1 node, 2 GPUs, XL).
>
> Deliverable: Time per iteration with overlap, with 1-2 sentences comparing.

| Setting | Time / iter (ms) |
|---------|-----------------:|
| naive per-parameter | 897.804 |
| flattened | 918.199 |
| overlapped per-parameter | 802.866 |

**Answer:** Asynchronous per-parameter reduction lowered measured step time by 10.6% relative to naive per-parameter reduction (1.12× speedup) and by 12.6% relative to the flattened version (1.14× speedup). These single runs on a shared server show the observed performance difference; the separate Nsight analysis in (b) confirms concurrent backward and NCCL kernel intervals.

[benchmark_ddp_overlap.py](cs336_systems/benchmark_ddp_overlap.py) ran on 2026-12-10 with the same XL model, two RTX 4090 D GPUs (0 and 1), BF16 parameters/gradients/Adam moments, global batch 4, context length 512, AdamW defaults, 5 warmups, and 10 measured iterations as the preceding expandable-allocator comparison. It wraps the model in `DDPIndividualParameters`, launches reductions from post-accumulation hooks, and calls `finish_gradient_synchronization()` before the optimizer step. The timer includes the full training step and ends after CUDA synchronization; it does not introduce a separate synchronized communication timing region after backward. The reported value is the mean over iterations of the maximum rank duration. The run exited with code 0 and released GPU memory; BF16 XL numerical correctness was not checked.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 .venv/bin/python -m cs336_systems.benchmark_ddp_overlap
```

Artifacts: [result and comparison](results/ddp_overlap/20261210-104035-remote-bf16/results.json), [raw output](results/ddp_overlap/20261210-104035-remote-bf16/run.txt), [environment and source hashes](results/ddp_overlap/20261210-104035-remote-bf16/environment.json), [measured benchmark](results/ddp_overlap/20261210-104035-remote-bf16/benchmark_ddp_overlap.py), and [measured DDP class](results/ddp_overlap/20261210-104035-remote-bf16/ddp_individual_parameters.py).

### (b)
> Use Nsight to compare the initial DDP and the overlapping DDP traces.
>
> Deliverable: 2 screenshots showing that communication is or isn't overlapped with the backward pass.

**Answer:** Captured both implementations with Nsight Systems 2024.6.2 on 2026-12-10, using the same two GPUs, XL/BF16 configuration, and expandable allocator. [profile_ddp.py](cs336_systems/profile_ddp.py) warms up for 5 steps and captures 3 steps per rank with CUDA and NVTX tracing; CPU sampling and context-switch tracing are disabled. Screenshots were omitted at the user's request; raw reports and event-level analysis are retained instead.

| Implementation | Rank / GPU | Mean backward–NCCL overlap (ms/step) | Mean fraction of backward GPU kernel time overlapped |
|----------------|-----------:|----------------------------------:|----------------------------------------------------:|
| naive per-parameter | 0 | 0.000 | 0.0% |
| naive per-parameter | 1 | 0.000 | 0.0% |
| overlapped per-parameter | 0 | 187.828 | 97.5% |
| overlapped per-parameter | 1 | 197.663 | 97.3% |

[analyze_ddp_overlap.py](scripts/analyze_ddp_overlap.py) correlates GPU kernels with CUDA runtime launches in each rank's NVTX backward range, then intersects the union of non-NCCL backward kernel intervals with the union of NCCL kernel intervals on the same GPU. Every captured step contains 5,130 backward compute kernels and 435 NCCL kernels, across both ranks and both implementations. The naive implementation has no such intersection; the asynchronous implementation has concurrent intervals on both GPUs. These percentages measure kernel-interval concurrency, not eliminated communication cost or network-transfer utilization; NCCL kernels can include waiting. Profiler timings are separate from the unprofiled benchmark in (a).

Both captures and local report conversions completed. Nsight emitted warnings about missing/incomplete CUDA or NVTX events; these warnings are preserved in the analysis JSON, and the comparison is restricted to the six step ranges per implementation with consistent kernel counts and complete runtime correlations. The older server Nsight 2023.4.4 failed to import the initial overlap trace, so both final captures used a user-local copy of the 2024.6.2 collector and the matching local importer. No system installation was changed. BF16 XL numerical correctness remains unchecked.

Artifacts: [per-step CSV](results/ddp_overlap/20261210-104907-nsys-2024/kernel_overlap.csv), [summary and diagnostics](results/ddp_overlap/20261210-104907-nsys-2024/kernel_overlap.json), [capture commands and hashes](results/ddp_overlap/20261210-104907-nsys-2024/environment.json), [naive report](results/ddp_overlap/20261210-104907-nsys-2024/naive.nsys-rep), and [overlap report](results/ddp_overlap/20261210-104907-nsys-2024/overlap.nsys-rep). Binary traces and exported SQLite databases remain local and are ignored by Git under the existing profiling-artifact rules.

After exporting both reports to `naive.sqlite` and `overlap.sqlite` with `nsys export --type sqlite`, reproduce the analysis with:

```bash
python scripts/analyze_ddp_overlap.py results/ddp_overlap/20261210-104907-nsys-2024
```

---

## Problem (ddp_overlap_bucketed): 8 points

> Implement a bucketed DDP container (`__init__(module, bucket_size_mb)`, `forward`, `finish_gradient_synchronization`), assigning parameters to buckets in reverse order of `model.parameters()`.
>
> Deliverable: Implement `adapters.get_ddp_bucketed` (and optionally `ddp_bucketed_on_after_backward`, `ddp_bucketed_on_train_batch_start`); pass `pytest tests/test_ddp.py` (run ~5 times).

**Answer:** [DDPBucketed](cs336_systems/ddp_bucketed.py) broadcasts parameters at initialization, groups unique trainable parameters in reverse order using decimal MB, and registers post-accumulation hooks. Each fully ready bucket is flattened and asynchronously SUM-reduced in a consistent bucket order across ranks. Before the optimizer step, synchronization waits for reductions, averages each buffer, copies its slices back to the gradients, and clears pending work; the batch-start adapter resets readiness counters.

On 2026-12-11, five complete CPU/Gloo runs passed all six cases each (30 passes), covering three bucket limits, tied weights, frozen parameters, and five optimizer steps against the full-batch reference. CPU execution was explicitly selected with `CUDA_VISIBLE_DEVICES='' uv run pytest tests/test_ddp.py -q`. One additional attempt encountered a conflict on the test fixture's fixed port 12390 during process-group setup; after the port became free, four retry runs passed, in addition to the initial successful run.

---

## Problem (ddp_bucketed_benchmarking): 3 points

### (a)
> Benchmark bucketed DDP (1 node, 2 GPUs, XL) with max bucket sizes 1, 10, 100, 1000 MB. Compare with previous experiments — do results align with expectations? If not, why? What setup changes would make results align?
>
> Deliverable: Time per iteration for various bucket sizes; 3-4 sentence commentary.

| Bucket size (MB) | Reductions / step | Time / iter (ms) | Step-time standard deviation (ms) |
|-----------------:|------------------:|-----------------:|----------------------------------:|
| individual-parameter baseline | 435 | 806.043 | 5.188 |
| 1 | 386 | 804.883 | 1.149 |
| 10 | 339 | 795.814 | 1.443 |
| 100 | 49 | 787.832 | 2.190 |
| 1000 | 5 | 804.879 | 7.241 |

**Answer:** The 100 MB setting was fastest in this sweep, reducing step time by 2.3% relative to the fresh individual-parameter overlap baseline; its 787.832 ms is also below the earlier naive 897.804 ms and flattened 918.199 ms runs, although those were measured the previous day. The modest benefit is consistent with this model's large tensors: individual BF16 matrices occupy 5.12, 20.48, or 32 MB, and parameters are never split, so the 1 MB and 10 MB limits still require 386 and 339 reductions. The rise at 1000 MB is consistent with delaying communication until larger buckets are ready and leaving less overlap, while concatenation and copying add work; this sweep alone does not isolate these causes. A larger local batch would provide more backward computation to overlap, and a model with smaller tensors or a faster interconnect would help test when reduced call overhead produces larger gains.

Measured on 2026-12-11 using GPUs 0 and 1 (RTX 4090 D, 24 GB each, PCIe `PIX` topology), PyTorch 2.6.0+cu124 and NCCL 2.21.5. All five configurations use the same XL model (1,998,235,200 parameters), BF16 parameters/gradients/Adam moments, global batch 4, context 512, AdamW defaults, 5 warmup steps, 10 measured steps, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Runs were sequential in table order on a shared server; each used fresh worker processes and identical seeds. The timer covers the complete step, including bucket-state reset and optimizer work, and stops after CUDA synchronization. Each reported mean and population standard deviation uses the maximum rank duration for each iteration; these standard deviations describe within-run variation, not uncertainty across repeated benchmark runs.

[benchmark_ddp_overlap.py](cs336_systems/benchmark_ddp_overlap.py) now accepts `--bucket-size-mb`; omitting it retains the individual-parameter baseline. The same source snapshot ran remotely in an isolated result directory, with local/remote SHA-256 hashes checked before execution. All runs exited with code 0, all final rank-0 losses were finite (6.1875), and GPUs 0 and 1 returned to 2 MiB allocated after the sweep. This is a timing result, not a full-batch BF16 XL numerical-equivalence or convergence check; correctness evidence above is from the CPU toy tests.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 uv run python -m cs336_systems.benchmark_ddp_overlap --bucket-size-mb 100
```

Repeat with `1`, `10`, and `1000`, or omit the option for the baseline. Artifacts: [summary CSV](results/ddp_bucketed/20261211-094340-remote-bf16/summary.csv), [per-rank timings and bucket layouts](results/ddp_bucketed/20261211-094340-remote-bf16/results.json), [environment, exact commands, and source hashes](results/ddp_bucketed/20261211-094340-remote-bf16/environment.json), and [source snapshot](results/ddp_bucketed/20261211-094340-remote-bf16/source/cs336_systems/benchmark_ddp_overlap.py). Raw logs and hardware snapshots are in the same result directory.

### (b)
> Assuming per-bucket compute time equals per-bucket communication time, model DDP communication overhead (time after backward) as a function of total parameter bytes `s`, all-reduce bandwidth `w`, per-call overhead `o`, and number of buckets `n_b`. Then derive the optimal bucket size.
>
> Deliverable: Equation for DDP overhead, and an equation for the optimal bucket size.

**Answer:** Let each of the $n_b$ equal-sized buckets contain $b=s/n_b$ bytes. Use an idealized pipeline in which each bucket's gradient computation takes $b/w$ seconds, matching its bandwidth-dependent transfer time, and each communication call adds $o$ seconds of exposed overhead. Thus the equal-time assumption applies to bulk transfer, with call overhead accounted for separately; $w$ is treated as constant across bucket sizes.

The first communication starts after the first bucket's gradients are computed. Since each reduction takes $b/w+o$, the communication stream finishes at $b/w+n_b(b/w+o)$, while backward alone finishes at $n_b b/w$. Their difference is the exposed communication overhead:

$$
T_{\mathrm{overhead}}(n_b)
=n_b o+\frac{s}{n_b w}.
$$

The first term penalizes many small calls; the second is the final bucket's transfer that cannot overlap backward. Treating $n_b$ as continuous, for $s,w,o>0$:

$$
\frac{dT}{dn_b}=o-\frac{s}{w n_b^2}=0
\quad\Longrightarrow\quad
n_b^*=\sqrt{\frac{s}{wo}},
\qquad
b^*=\frac{s}{n_b^*}=\sqrt{swo}\ \text{bytes}.
$$

The second derivative $2s/(w n_b^3)>0$ confirms a minimum. Enforce $n_b\geq1$ (so the continuous optimal size is $\min(s,\sqrt{swo})$), then evaluate the neighboring feasible integer bucket counts. If $o=0$, this idealized model favors the smallest feasible buckets. Actual buckets must respect whole-parameter boundaries, and bandwidth, copy costs, and gradient-ready times need not be uniform, so this model explains the tradeoff rather than predicting the measured 100 MB optimum exactly.

---

## Problem (communication_accounting): 10 points

> XXL model: d_model = 16384, d_ff = 53248, num_blocks = 126; each block = two linear layers (d_model→d_ff, d_ff→d_model). No activation checkpointing; activations and gradient communication in BF16; accumulated gradients, master weights, and optimizer state in FP32.

### (a)
> Memory for FP32 master weights, accumulated gradients, and optimizer states on a single device? Memory saved for backward (BF16)? How many H100 80GB GPUs worth is this?
>
> Deliverable: Your calculations and a one-sentence response.

**Answer:** Let $D=16{,}384$, $F=53{,}248$, $L=126$, and $B$ be the number of tokens processed in the unsharded batch (number of sequences times sequence length). Ignore biases, matching the handout's two-matrix FFN model, and assume Adam with two FP32 moment tensors. Use decimal units: $1\ \mathrm{GB}=10^9$ bytes and $1\ \mathrm{TB}=10^{12}$ bytes. The question does not specify $B$, so activation memory and the final device count remain functions of $B$.

Each block has $DF+FD=2DF$ parameters, giving

$$
P=2LDF=219{,}848{,}638{,}464\quad(219.849\text{ billion parameters}).
$$

| Persistent state | Bytes per parameter | Total (GB) |
|------------------|--------------------:|-----------:|
| FP32 master weights | 4 | 879.395 |
| FP32 accumulated gradients | 4 | 879.395 |
| FP32 Adam first and second moments | 8 | 1,758.789 |
| **Total** | **16** | **3,517.578** |

Thus $M_{\mathrm{state}}=16P=3{,}517{,}578{,}215{,}424$ bytes, or 3.518 TB (3,276 GiB).

For backward, each block needs the inputs to its two linear layers: $X\in\mathbb{R}^{B\times D}$ and $H\in\mathbb{R}^{B\times F}$. These are used to compute the two weight gradients, as shown in the [Scaling Book's simplified forward/backward algorithm](https://jax-ml.github.io/scaling-book/training/#what-do-we-mean-by-scaling). Without activation checkpointing, retaining these BF16 tensors across all blocks costs

$$
M_{\mathrm{activations}}(B)=2LB(D+F)
=17{,}547{,}264B\ \text{bytes}
=0.017547264B\ \text{GB}.
$$

The first linear layer's input is the preceding block's output, so it is counted once, not as two independent saved tensors. Here "saved for backward" means retained activations, not memory savings from checkpointing.

The capacity-equivalent number of 80 GB H100s is therefore

$$
N_{80}(B)=\left\lceil\frac{3{,}517{,}578{,}215{,}424+17{,}547{,}264B}{80\times10^9}\right\rceil.
$$

For illustration only, using 4 sequences of 512 tokens gives $B=2048$: saved activations occupy 35.937 GB, the total is 3,553.515 GB, and $\lceil44.419\rceil=45$ GPUs worth of memory. Persistent state alone occupies 43.970 such GPUs' capacity, rounding up to 44.

In one sentence: the requested state consumes 3.518 TB plus 17.547 MB of saved BF16 activations per token, equivalent to 45 H100 80 GB GPUs for the illustrative 2,048-token batch. This is the requested tensor-storage accounting, not a runnable GPU-count guarantee: additional BF16 weight copies, temporary gradient/communication buffers, kernel workspaces, and allocator overhead are excluded.

### (b)
> With master weights, optimizer state, gradients, and half of activations sharded across N_FSDP devices, write an expression for per-device memory. What N_FSDP is needed to fit within 1 TPU v5p (95 GB)?
>
> Deliverable: Your calculations and a one-sentence response.

**Answer:** Write $S=16P$ for persistent state and $A(B)=2LB(D+F)$ for saved activations. Interpreting "half" as half of the activation **bytes**, with fixed global token count $B$, the per-device memory is

$$
M(N,B)=\frac{S+A(B)/2}{N}+\frac{A(B)}{2}.
$$

The replicated half is a memory floor. For $A(B)/2<95\times10^9$, the smallest integer satisfying the strict capacity bound is

$$
N_{\min}(B)=\left\lfloor\frac{S+A(B)/2}{95\times10^9-A(B)/2}\right\rfloor+1.
$$

If the denominator is nonpositive, no finite $N$ suffices. For the illustrative $B=2048$, $A/2=17.968398336$ GB, giving $M(45)=96.536$ GB and $M(46)=94.828$ GB: **46 devices** are required under this accounting model.

The handout's alternative wording "every second layer" needs care because the two saved tensors have different widths. More generally, if $A_s$ bytes are sharded and $A_r$ replicated, use $M=(S+A_s)/N+A_r$. Sharding the $B\times D$ inputs but replicating the $B\times F$ intermediates gives $A_s=2LBD$, $A_r=2LBF$ and **53 devices** at $B=2048$; reversing those choices gives **41**. Thus 46 is the literal half-bytes answer, not a claim that either alternating-tensor layout occupies equal bytes. Temporary storage remains excluded as in (a).

### (c)
> Forward pass only. W_ici = 2 · 9 · 10¹⁰, C = 4.6 · 10¹⁴ FLOP/s, M_X = 2, M_Y = 1, X = 16 (FSDP), Y = 4 (TP). At what per-device batch size is the model compute bound? What is the overall batch size?
>
> Deliverable: Your calculations and a one-sentence response.

**Answer:** For the fixed $N=XY=64$ device mesh, use the [Scaling Book's mixed FSDP/TP forward-pass model](https://jax-ml.github.io/scaling-book/training/#combining-fsdp-and-tensor-parallelism), with BF16 communication and ideal overlap between the two communication axes:

$$
T_{\mathrm{compute}}=\frac{4BDF}{XYC},\qquad
T_{\mathrm{FSDP}}=\frac{4DF}{YW_{\mathrm{ici}}M_X},\qquad
T_{\mathrm{TP}}=\frac{4BD}{XW_{\mathrm{ici}}M_Y}.
$$

These times are per block; multiplying all three by $L$ does not change the boundary. Requiring $T_{\mathrm{compute}}>\max(T_{\mathrm{FSDP}},T_{\mathrm{TP}})$ gives

$$
\frac{B}{X}>\frac{C}{W_{\mathrm{ici}}M_X},\qquad
Y<\frac{FM_YW_{\mathrm{ici}}}{C}.
$$

Here $\alpha=C/W_{\mathrm{ici}}=2555.5556$, and the TP condition holds because $4<20.8362$. Therefore

$$
B>\frac{16\times2555.5556}{2}=20{,}444.4444\ \text{tokens},
\qquad
\frac{B}{XY}>319.4444\ \text{tokens per device}.
$$

Rounding the amortized per-device count up to **320 tokens** gives a global batch of **20,480 tokens**. Each four-device TP group processes the same **1,280 token positions**, with features split across its devices: $B/X$ and $B/(XY)$ are different quantities. If only divisibility by the 16 FSDP groups is required, the smallest integer choice is $B=20{,}448$ (1,278 positions per TP group, or 319.5 amortized tokens/device); at 20,432 tokens, compute still takes less time than FSDP communication. These are ideal bandwidth-model boundaries, not measured TPU throughput or memory-fit guarantees, and they use the stipulated fixed split rather than an optimized continuous choice of $X,Y$.

### (d)
> What other tricks can reduce the overall batch size while retaining high throughput?
>
> Deliverable: A one-paragraph response, backed by references and/or equations.

**Answer:** At fixed device count, shifting devices from FSDP to tensor parallelism reduces $X$ and hence the global batch floor $B>X\alpha/M_X$, provided TP still satisfies $Y<FM_Y/\alpha$; assigning more physical mesh bandwidth to the limiting collective has the same effect. [Mixed FSDP/TP analysis](https://jax-ml.github.io/scaling-book/training/#combining-fsdp-and-tensor-parallelism). Pipeline parallelism can replace some batch-axis parallelism, but its idle time must be controlled: with $p$ stages, $m$ microbatches and $v$ interleaved chunks, the simple bubble-to-useful-work ratio is $(p-1)/(vm)$, so interleaving can improve utilization without merely increasing the global batch. Communication prefetching and asynchronous overlap help approach the ideal bound. Gradient accumulation alone reduces microbatch memory, not the effective batch per optimizer update, so it is not a solution to the small-global-batch objective. [Ultra-Scale Playbook: accumulation and pipeline schedules](https://nanotron-ultrascale-playbook.static.hf.space/index.html).

Reproduce the numerical calculations with `python scripts/communication_accounting.py`. The script checks both sides of the memory and compute/communication boundaries; it performs arithmetic only and allocates no model tensors.

---

# 3. Optimizer State Sharding

## Problem (optimizer_state_sharding): 15 points

> Implement a sharded optimizer wrapper (`__init__(params, optimizer_cls, **kwargs)`, `step(closure, **kwargs)`, `add_param_group(param_group)`) where each rank updates its shard and broadcasts updated parameters.
>
> Deliverable: Implement `adapters.get_sharded_optimizer`; pass `uv run pytest tests/test_sharded_optimizer.py` (run ~5 times).

**Answer:** [ShardedOptimizer](cs336_systems/sharded_optimizer.py) assigns each parameter to the rank with the fewest assigned elements, keeps full parameter groups for gradient clearing, and constructs a local optimizer from only the owned parameters. Each step updates local parameters and broadcasts every parameter from its owner in a consistent order. Added groups preserve their hyperparameters and are forwarded to the local optimizer, including creating one on an initially empty rank; closures are also executed on empty ranks.

The two CPU/Gloo assignment cases passed five consecutive runs (10 passes); after the empty-rank closure fix, both cases passed again. On 2026-12-11, additional two-GPU NCCL checks passed for dynamic groups, initially empty ranks, distinct group learning rates, momentum-state ownership, full-model gradient clearing, broadcasts, and closures under `torch.no_grad()`. The custom BF16 AdamW implementation also matched its unsharded reference exactly for five updates on small tensors on both GPUs. [GPU check output](results/sharded_optimizer/20261211-111127-remote-bf16/gpu-correctness.txt) and [reproducible check](results/sharded_optimizer/20261211-111127-remote-bf16/source/cs336_check_sharded_optimizer_gpu.py).

---

## Problem (optimizer_state_sharding_accounting): 5 points

### (a)
> Profile peak memory with and without optimizer state sharding (1 node, 2 GPUs, XL): after model init, directly before the optimizer step, and directly after. Do results align with expectations? Break down memory by component.
>
> Deliverable: 2-3 sentence response with peak memory results and a breakdown.

| Setting | After init peak (GB) | Before opt step peak (GB) | After opt step peak (GB) |
|---------|---------------------:|--------------------------:|-------------------------:|
| no sharding | 3.997 | 20.061 | 20.061 |
| sharded | 3.997 | 16.077 | 16.077 |

**Answer:** Sharding reduced the warmed-up peak by 3.983 GB (19.9%), matching the reduction in the larger rank's Adam moment storage while full parameters and gradients remained replicated. Rank 0 owns 1,002,395,200 parameters and rank 1 owns 995,840,000, so their BF16 moment tensors occupy 4.010 and 3.983 GB respectively, compared with 7.993 GB per rank without sharding. The total peak falls by less than half because sharding does not remove model weights, gradients, activation storage, or DDP buffers.

All GB values use $10^9$ bytes and report the maximum over the two ranks. The main table uses PyTorch's `max_memory_allocated()`: initialization is measured after model/DDP/optimizer construction, and the other two values are running peaks since the start of a separate warmed-up profiling step. Peaks are reset once before that step, not between its before/after-optimizer checkpoints; the matching values mean the optimizer did not exceed the earlier peak. These metrics exclude allocations outside PyTorch's allocator, such as some NCCL/context memory; reserved-memory metrics are retained separately in the raw results.

Adam allocates its moments lazily, so the first training step differs:

| Setting | First-step before-opt peak (GB) | First-step after-opt peak (GB) |
|---------|--------------------------------:|-------------------------------:|
| no sharding | 12.067 | 16.184 |
| sharded | 12.067 | 12.200 |

For comparison, the following is **live allocation directly after the warmed-up optimizer step**, not a decomposition of the earlier peak:

| Component (GB, maximum rank) | No sharding | Sharded |
|-----------------------------|------------:|--------:|
| BF16 parameters | 3.996 | 3.996 |
| BF16 gradients | 3.996 | 3.996 |
| BF16 Adam moments | 7.993 | 4.010 |
| Other live allocation | 0.038 | 0.038 |
| Total live allocation | 16.024 | 12.040 |

This experiment uses the same BF16 custom AdamW as the earlier benchmarks, with BF16 moments and no FP32 master weights. It does not use the FP32 state accounting assumed in §2.4. Activations, concatenated gradient buckets, and temporary optimizer tensors contribute to the peak rather than remaining in the live-state table.

### (b)
> Time per iteration with and without optimizer state sharding (1 node, 2 GPUs, XL).
>
> Deliverable: 2-3 sentence response with your timings.

| Setting | Time / iter (ms) | Within-run standard deviation (ms) |
|---------|-----------------:|-----------------------------------:|
| no sharding | 780.235 | 1.297 |
| sharded | 980.365 | 1.527 |

**Answer:** Sharding increased measured step time by 200.130 ms (25.7%) in this comparison. Although each rank updates only about half the parameters, the implementation adds 435 parameter broadcasts after the local update while retaining full-gradient DDP all-reduces; that additional communication is a plausible contributor to the slowdown, but these end-to-end measurements do not isolate its cost. This is a single paired run on a shared server, not a repeated performance study.

[benchmark_sharded_optimizer.py](cs336_systems/benchmark_sharded_optimizer.py) ran on 2026-12-11 with two RTX 4090 D GPUs (0 and 1), NCCL, the XL model, global batch 4, context 512, vocabulary 10,000, BF16 parameters/gradients/moments, custom AdamW defaults, and the same 100 MB `DDPBucketed` wrapper in both modes. The expandable allocator, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` match the earlier runs. Each fresh process run used five warmup updates, ten timed updates, and one separate warmed-up memory-profiling update. The first warmup also captured first-step memory; timed iterations contained no memory snapshots and ended with CUDA synchronization. Reported timing is the mean of the maximum rank duration per iteration, with population standard deviation over those ten maxima.

Both runs exited successfully and GPUs 0 and 1 returned to 2 MiB allocated. Final recorded losses were finite and identical between modes for each rank, but the full XL parameter tensors were not compared and convergence was not assessed; the exact-match correctness check used small BF16 tensors. Run the modes separately:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 uv run python -m cs336_systems.benchmark_sharded_optimizer
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 uv run python -m cs336_systems.benchmark_sharded_optimizer --sharded
```

Artifacts: [per-rank timings and memory](results/sharded_optimizer/20261211-111127-remote-bf16/results.json), [memory CSV](results/sharded_optimizer/20261211-111127-remote-bf16/memory.csv), [summary in decimal GB](results/sharded_optimizer/20261211-111127-remote-bf16/summary.json), [environment, exact commands, and verified source hashes](results/sharded_optimizer/20261211-111127-remote-bf16/environment.json), and [benchmark snapshot](results/sharded_optimizer/20261211-111127-remote-bf16/source/cs336_systems/benchmark_sharded_optimizer.py). Raw output and before/after hardware snapshots are retained in the same directory.

### (c)
> How does this approach differ from ZeRO stage 1 (ZeRO-DP P_os, Rajbhandari et al., 2020)?
>
> Deliverable: 2-3 sentence summary of differences, especially memory and communication volume.

**Answer:** Like ZeRO stage 1, this wrapper partitions optimizer state and local parameter updates while retaining full model parameters and gradients on each rank; our BF16-only experiment differs from the paper's mixed-precision accounting, which also partitions FP32 master weights and moments. Our implementation keeps a complete DDP gradient all-reduce and then broadcasts every updated parameter separately, whereas the ZeRO communication schedule coordinates gradient reductions with parameter gathering to retain standard DP's overall communication volume, so our simplified wrapper introduces extra traffic and many additional calls. The paper's stage-1 model-state formula is $4P+12P/N$ bytes, while our BF16 parameters, gradients, and two BF16 moments ideally require $4P+4P/N$ bytes, excluding transient storage and whole-parameter shard imbalance. [Rajbhandari et al., §§3.1, 5.1 and 7](https://arxiv.org/pdf/1910.02054).
