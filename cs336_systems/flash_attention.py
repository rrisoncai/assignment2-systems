import math

import torch
import triton
import triton.language as tl

class FlashAttentionPytorch(torch.autograd.Function):
    @staticmethod
    @torch.compile
    def forward(ctx, q, k, v, is_causal=False):
        BLOCK_Q = 32
        BLOCK_K = 32
        device = q.device
        D = q.shape[-1]
        B, N_Q, D = q.shape
        N_K = k.shape[-2]
        scale = 1 / math.sqrt(D)
        q_idx = torch.arange(0, N_Q, device=device)
        k_idx = torch.arange(0, N_K, device=device)
        out = torch.zeros_like(q, device=device)
        L = torch.zeros((B, N_Q), device=device)

        for q_start in range(0, N_Q, BLOCK_Q):
            q_tile = q[:, q_start: q_start + BLOCK_Q, :]

            B, Q, _ = q_tile.shape
            row_max = torch.full((B, Q), -float("inf"), dtype=torch.float32, device=device)
            row_sum = torch.zeros((B, Q), dtype=torch.float32, device=device)
            out_accum = torch.zeros((B, Q, D), dtype=torch.float32, device=device)

            for k_start in range(0, N_K, BLOCK_K):
                k_tile = k[:, k_start:k_start + BLOCK_K, :]
                v_tile = v[:, k_start:k_start + BLOCK_K, :]

                scores = q_tile @ k_tile.transpose(-2, -1) * scale

                if is_causal:
                    qi = q_idx[q_start:q_start + Q]
                    ki = k_idx[k_start:k_start + k_tile.shape[-2]]
                    causal_mask = qi[:, None] >= ki[None, :]
                    scores = torch.where(causal_mask, scores, float("-inf"))

                block_max = scores.amax(dim=-1)
                row_max_new = torch.maximum(row_max, block_max)
                rescale = torch.exp(row_max - row_max_new)
                exp_scores = torch.exp(scores - row_max_new[..., None])

                row_sum_new = row_sum * rescale + exp_scores.sum(dim=-1)
                out_accum_new = out_accum * rescale[..., None] + exp_scores.to(v_tile.dtype) @ v_tile
                row_max = row_max_new
                row_sum = row_sum_new
                out_accum = out_accum_new
        
            out[:, q_start:q_start + Q, :] = out_accum / row_sum[..., None]

            L[:, q_start:q_start + Q] = row_max + torch.log(row_sum)
        ctx.save_for_backward(L, q, k, v, out)
        ctx.is_causal = is_causal
        return out
    
    @staticmethod
    @torch.compile
    def backward(ctx, grad_o):
        L, q, k, v, out = ctx.saved_tensors
        is_causal = ctx.is_causal
        _, _, D = q.shape
        scale = 1 / math.sqrt(D)

        S = (q @ k.mT) * scale

        if is_causal:
            qi = torch.arange(q.shape[-2], device=q.device)
            ki = torch.arange(k.shape[-2], device=q.device)
            S = S.masked_fill(qi[:, None] < ki[None, :], float("-inf"))
        P = torch.exp(S - L[..., None])

        dV = P.to(grad_o.dtype).mT @ grad_o
        dP = grad_o @ v.mT
        D = (out * grad_o).sum(dim=-1, keepdim=True)
        dS = P * (dP - D)
        dQ = (dS.to(k.dtype) @ k) * scale
        dK = (dS.to(q.dtype).mT @ q) * scale
        return dQ, dK, dV, None

class FlashAttentionTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, is_causal=False):
        B, Q, D = q.shape
        B, K, D = k.shape
        H = 1
        
        device = q.device
        o = torch.zeros_like(q, device=device)
        l = torch.zeros((B, Q), device=device)
        grid = (triton.cdiv(Q, 32), B)
        flash_fwd_kernel[grid](
            q, k, v, o, l,
            q.stride(0), 0, q.stride(1), q.stride(2),
            k.stride(0), 0, k.stride(1), k.stride(2),
            v.stride(0), 0, v.stride(1), v.stride(2),
            o.stride(0), 0, o.stride(1), o.stride(2),
            l.stride(0), 0, l.stride(1),
            H, Q, K, 1 / math.sqrt(D), D,
            32, 32, is_causal)
    
        ctx.save_for_backward(l, q, k, v, o)
        ctx.is_causal = is_causal
        return o
    @staticmethod
    def backward(ctx, grad_o):
        return FlashAttentionPytorch.backward(ctx, grad_o)

@triton.jit
def flash_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    lse_ptr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_lb, stride_lh, stride_lm,
    H,
    N_Q,
    N_K,
    scale,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    if scale is None:
        scale = tl.rsqrt(D)

    row_max = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    row_sum = tl.zeros((BLOCK_M,), tl.float32)
    out_accum = tl.zeros((BLOCK_M, D), tl.float32)

    q_tile_id = tl.program_id(0)
    batch_head_id = tl.program_id(1)

    batch_id = batch_head_id // H
    head_id = batch_head_id % H
    d_idx = tl.arange(0, D)
    q_idx = q_tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
    q_mask = q_idx < N_Q
    q_ptrs = q_ptr + batch_id * stride_qb + head_id * stride_qh + q_idx[:, None] * stride_qm + d_idx[None, :] * stride_qd
    q_tile = tl.load(q_ptrs, mask=q_mask[:, None], other=0)
    kv_offsets = tl.arange(0, BLOCK_N)
    kv_end = N_K
    if IS_CAUSAL:
        kv_end = tl.minimum(N_K, (q_tile_id + 1) * BLOCK_M)

    for kv_start in tl.range(0, kv_end, BLOCK_N):
        k_idx = kv_start + kv_offsets
        k_mask = k_idx < N_K
        k_ptrs = k_ptr + batch_id * stride_kb + head_id * stride_kh + k_idx[:, None] * stride_kn + d_idx[None, :] * stride_kd
        k_tile = tl.load(k_ptrs, mask=k_mask[:, None], other=0)

        scores = tl.dot(q_tile, tl.trans(k_tile)) * scale
        scores = tl.where(k_mask[None, :], scores, float("-inf"))

        if IS_CAUSAL:
            causal_mask = q_idx[:, None] >= k_idx[None, :]
            scores = tl.where(causal_mask, scores, float("-inf"))

        v_ptrs = v_ptr + batch_id * stride_vb + head_id * stride_vh + k_idx[:, None] * stride_vn + d_idx[None, :] * stride_vd
        v_tile = tl.load(v_ptrs, mask=k_mask[:, None], other=0)
        block_max = tl.max(scores, axis=1)
        row_max_new = tl.maximum(row_max, block_max)
        rescale = tl.exp(row_max - row_max_new)
        exp_scores = tl.exp(scores - row_max_new[:, None])

        row_sum_new = row_sum * rescale + tl.sum(exp_scores, axis=1)
        out_accum_new = out_accum * rescale[:, None] + tl.dot(exp_scores.to(v_tile.dtype), v_tile)
        row_max = row_max_new
        row_sum = row_sum_new
        out_accum = out_accum_new
    
    out = out_accum / row_sum[:, None]
    o_ptrs = o_ptr + batch_id * stride_ob + head_id * stride_oh + q_idx[:, None] * stride_om + d_idx[None, :] * stride_od
    tl.store(o_ptrs, out, mask=q_mask[:, None])

    lse = row_max + tl.log(row_sum)
    lse_ptrs = lse_ptr + batch_id * stride_lb + head_id * stride_lh + q_idx * stride_lm
    tl.store(lse_ptrs, lse, mask=q_mask)
