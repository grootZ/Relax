# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Numerical contract of the XMLIR `custom_ops::hc_read_*` kernels.

`xmlir_mix` must reproduce the eager `gated_residual_mix` forward within bf16
rounding and its parameter / input gradients within bf16 reduction noise; the
raw kernels are checked against autograd on the fp32 expression for every
stream count and both norm chunk sizes.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="HC read custom op requires XPU")

from relax.models.qwen3_8.ops.hc_fused_mix import gated_residual_mix, xmlir_mix  # noqa: E402

_DTYPES = [torch.bfloat16, torch.float32]
# (rows, width per stream, streams): 256 / 1024 cover one and several norm chunks.
_SHAPES = [(8192, 2560, 4), (3, 256, 2), (17, 1024, 1), (65, 512, 3)]


@pytest.fixture
def op():
    ops = getattr(torch.ops, "custom_ops", None)
    if ops is None or not hasattr(ops, "hc_read_norm_fwd"):
        pytest.skip("XMLIR custom_ops.hc_read_* not registered")
    return ops


def _norm_reference(x, w0, n, eps):
    streams = x.float().unflatten(-1, (n, -1))
    return ((streams * torch.rsqrt(streams.pow(2).mean(-1, keepdim=True) + eps)).flatten(-2) * (1 + w0.float())).to(
        x.dtype
    )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("rows,width,n", _SHAPES)
def test_hc_read_norm_forward_backward(op, dtype, rows, width, n):
    torch.manual_seed(45)
    x = (torch.randn(rows, n * width, device="cuda", dtype=dtype) * 0.5).requires_grad_()
    w0 = torch.randn(n * width, device="cuda", dtype=dtype).requires_grad_()
    eps = 1e-6

    xn, rstd = op.hc_read_norm_fwd(x, w0, n, eps)
    assert rstd.shape == (rows * n, 64) and rstd.dtype == torch.float32
    ref = _norm_reference(x, w0, n, eps)
    if dtype == torch.float32:
        torch.testing.assert_close(xn, ref, rtol=1e-5, atol=1e-5)
    else:
        assert (xn != ref).float().mean().item() < 1e-4, (xn != ref).float().mean().item()

    x32 = x.detach().float().requires_grad_()
    w32 = w0.detach().float().requires_grad_()
    ref32 = _norm_reference(x32, w32, n, eps)
    # The kernel receives the upstream gradient rounded to the activation dtype.
    upstream = torch.randn_like(ref32).to(dtype).float()
    want_dx, want_dw = torch.autograd.grad(ref32, (x32, w32), upstream)

    dx, dw = op.hc_read_norm_bwd(upstream.to(dtype).contiguous(), x, w0, rstd, n)
    if dtype == torch.float32:
        torch.testing.assert_close(dx.float(), want_dx, rtol=2e-5, atol=2e-5)
    else:
        assert ((dx.float() - want_dx).abs().max() / want_dx.abs().max()).item() < 2e-2
    # The dw sum runs over thousands of rows; compare relative to its largest magnitude.
    assert ((dw - want_dw).abs().max() / want_dw.abs().max()).item() < 2e-2


def test_hc_read_mix_forward_backward(op):
    torch.manual_seed(45)
    rows, width, n = 300, 256, 4
    xn = ((torch.randn(rows, n * width, device="cuda") * 0.5).to(torch.bfloat16)).requires_grad_()
    logits = (torch.randn(rows, n * width, device="cuda") * 2).requires_grad_()
    dout = torch.randn(rows, width, device="cuda").to(torch.bfloat16)

    out = op.hc_read_mix_fwd(xn, logits, n)
    ref = (torch.sigmoid(logits).unflatten(-1, (n, -1)) * xn.float().unflatten(-1, (n, -1))).mean(-2)
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=1e-2)

    want_dlogits, want_dxn = torch.autograd.grad(ref, (logits, xn), dout.float())
    dxn, dlogits = op.hc_read_mix_bwd(dout, xn.detach(), logits.detach(), n)
    # Saturated gates make single dlogits entries arbitrarily small, so only the
    # error relative to the largest magnitude is meaningful.
    assert ((dxn.float() - want_dxn).abs().max() / want_dxn.abs().max()).item() < 2e-2
    assert ((dlogits - want_dlogits).abs().max() / want_dlogits.abs().max()).item() < 1e-4


# (rows, width per stream, streams, rank, projection scale). Unit-scale projections at
# width 2560 give gate logits of ~2500, where a single bf16 ulp of the GEMM flips the
# gate; the production projections are an order of magnitude smaller.
_MIX_SHAPES = [(8192, 2560, 4, 320, 0.05), (3, 256, 2, 64, 1.0)]


@pytest.mark.parametrize("rows,width,n,rank,scale", _MIX_SHAPES)
@pytest.mark.parametrize("has_inject", [True, False])
def test_xmlir_mix_matches_eager(rows, width, n, rank, scale, has_inject):
    torch.manual_seed(45)
    eps = 1e-6
    x = (torch.randn(rows, 1, n * width, device="cuda") * 0.5).to(torch.bfloat16).requires_grad_()
    weights = [
        torch.randn(n * width, device="cuda").to(torch.bfloat16).requires_grad_(),
        (torch.randn(rank, n * width, device="cuda") * scale).to(torch.bfloat16).requires_grad_(),
        (torch.randn(n * width, rank, device="cuda") * scale).to(torch.bfloat16).requires_grad_(),
    ]
    inject = (
        (torch.randn(n, n * width, device="cuda") * scale).to(torch.bfloat16).requires_grad_() if has_inject else None
    )
    leaves = (x, *weights) + ((inject,) if inject is not None else ())
    inputs = (x, *weights, inject)
    ref_leaves = tuple(t.detach().clone().requires_grad_() for t in leaves)
    ref_x, ref_w = ref_leaves[0], ref_leaves[1:4]
    ref_inject_w = ref_leaves[4] if inject is not None else None

    out, out_inject = xmlir_mix(*inputs, n, eps)
    ref, ref_inject = gated_residual_mix(ref_x, *ref_w, ref_inject_w, n, eps)
    assert out.shape == ref.shape and (out_inject is None) == (ref_inject is None)
    dout = torch.randn_like(ref)
    dout_inject = None if ref_inject is None else torch.randn_like(ref_inject)
    upstream = (dout.to(out.dtype), None if dout_inject is None else dout_inject.to(out_inject.dtype))
    ref_outputs, ref_upstream = (ref, ref_inject), (dout, dout_inject)
    if out_inject is None:
        outputs, upstream, ref_outputs, ref_upstream = (out,), upstream[:1], (ref,), ref_upstream[:1]
    else:
        outputs = (out, out_inject)
    grads = torch.autograd.grad(outputs, leaves, upstream)
    ref_grads = torch.autograd.grad(ref_outputs, ref_leaves, ref_upstream)

    torch.testing.assert_close(out.float(), ref.float(), rtol=1e-2, atol=1e-2)
    if ref_inject is not None:
        assert out_inject.shape == ref_inject.shape
        torch.testing.assert_close(out_inject.float(), ref_inject.float(), rtol=1e-2, atol=1e-2)
    for got, want, name in zip(grads, ref_grads, ("x", "norm", "down", "up", "inject")):
        if got is None:
            continue
        rel = (got.float() - want.float()).abs().max() / want.float().abs().max().clamp_min(1e-6)
        assert rel.item() < 2e-2, f"{name} gradient relative error {rel.item():.3e}"
