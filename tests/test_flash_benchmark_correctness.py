"""Check the benchmark's Triton path against float32 autograd, including BF16."""

import pytest
import torch

from cs336_systems.flash_attention import FlashAttentionTriton
from .test_attention import _attention_and_lse


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("d", [16, 32, 64, 128])
@pytest.mark.parametrize("nq,nk", [(128, 128), (37, 53)])
def test_benchmark_forward_backward(dtype, d, nq, nk):
    torch.manual_seed(0)
    q = torch.randn(1, nq, d, device="cuda", dtype=dtype, requires_grad=True)
    k, v = [torch.randn(1, nk, d, device="cuda", dtype=dtype, requires_grad=True) for _ in range(2)]
    grad_o = torch.randn_like(q)
    qr, kr, vr = [x.detach().float().requires_grad_() for x in (q, k, v)]
    ref, l_ref = _attention_and_lse(qr, kr, vr, True)
    grads_ref = torch.autograd.grad(ref, (qr, kr, vr), grad_o.float())
    with torch._dynamo.config.patch(cache_size_limit=256, automatic_dynamic_shapes=False):
        out = FlashAttentionTriton.apply(q, k, v, True)
        l = out.grad_fn.saved_tensors[0]
        grads = torch.autograd.grad(out, (q, k, v), grad_o)
    # BF16 rounds both saved output and gradients; compare to an FP32 reference.
    tolerance = 2e-2 if dtype == torch.bfloat16 else 1e-2
    for actual, expected in [(out, ref), (l, l_ref), *zip(grads, grads_ref)]:
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.float(), expected, rtol=tolerance, atol=tolerance)
