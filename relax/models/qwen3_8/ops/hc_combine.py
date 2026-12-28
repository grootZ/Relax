# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Copyright 2025-2026 RadixArk, Inc. (miles).
# SPDX-License-Identifier: Apache-2.0
# Adapted for Relax tensor layouts and explicit FP32 rounding.
"""Gated residual write and its first-order gradients, without intermediate
streams."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from relax.models.qwen3_8.ops.qsa_selector import _grid_or_fixed


@triton.jit(do_not_specialize=["items"])
def _combine_fwd(R, Y, A, O, items, C: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr, GRID: tl.constexpr):
    # items = rows * N; fixed grid, strided loop, unmasked accesses (BLOCK == C).
    for item in tl.range(tl.program_id(0), items, GRID):
        row = item // N
        c = tl.arange(0, BLOCK)
        offset = item * C + c
        r = tl.load(R + offset).to(tl.float32)
        y = tl.load(Y + row * C + c).to(tl.float32)
        a = tl.load(A + item).to(tl.float32)
        tl.store(O + offset, r + a * y)


@triton.jit(do_not_specialize=["rows"])
def _combine_bwd_dy(DO, Y, A, DY, rows, C: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr, GRID: tl.constexpr):
    # Fixed grid, strided loop over rows, unmasked accesses (BLOCK == C).
    for row in tl.range(tl.program_id(0), rows, GRID):
        c = tl.arange(0, BLOCK)
        dy = tl.full((BLOCK,), 0, tl.float32)
        for stream in tl.static_range(N):
            grad = tl.load(DO + (row * N + stream) * C + c).to(tl.float32)
            a = tl.load(A + row * N + stream).to(tl.float32)
            dy += a * grad
        tl.store(DY + row * C + c, dy)


@triton.jit(do_not_specialize=["rows"])
def _combine_bwd_da(
    DO, Y, DA, rows, C: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr, GRID: tl.constexpr, EXACT: tl.constexpr
):
    # dA[s] = <dO[s], y> for every stream of a row: one [N, C] tile and one
    # axis-1 reduction per row. Reducing per stream inside the dY loop (one
    # tl.sum per stream and row) costs about 70 ns per reduction on XPU3 and
    # made the fused kernel 3.9 ms instead of 2.7 ms for both kernels. The
    # sums are fp32; a store narrower than 64 lanes is widened on XPU3, so DA
    # has 64 lanes per row and the launcher copies the first N.
    stream = tl.arange(0, N)
    c = tl.arange(0, BLOCK)
    for row in tl.range(tl.program_id(0), rows, GRID):
        if EXACT:
            grad = tl.load(DO + (row * N + stream)[:, None] * C + c[None, :]).to(tl.float32)
            y = tl.load(Y + row * C + c).to(tl.float32)
        else:
            # Widths that are not a power of two: clamp the tail lanes and
            # zero them. Clamped loads are several times slower on XPU3, so
            # the exact path stays separate.
            safe = tl.minimum(c, C - 1)
            grad = tl.load(DO + (row * N + stream)[:, None] * C + safe[None, :]).to(tl.float32)
            y = tl.load(Y + row * C + safe).to(tl.float32)
            y = tl.where(c < C, y, 0.0)
        tl.store(DA + row * 64 + stream, tl.sum(grad * y[None, :], 1))


class _Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual: torch.Tensor, output: torch.Tensor, inject: torch.Tensor, n: int) -> torch.Tensor:
        r = residual.reshape(-1, residual.shape[-1]).contiguous()
        y = output.reshape(-1, output.shape[-1]).contiguous()
        a = inject.reshape(-1, n).contiguous()
        result = torch.empty_like(r)
        if r.shape[0]:
            grid = _grid_or_fixed(r.shape[0] * n)
            _combine_fwd[(grid,)](
                r,
                y,
                a,
                result,
                r.shape[0] * n,
                y.shape[-1],
                n,
                triton.next_power_of_2(y.shape[-1]),
                grid,
                enable_fp_fusion=False,
            )
        ctx.save_for_backward(y, a)
        ctx.n = n
        ctx.shapes = residual.shape, output.shape, inject.shape
        return result.reshape(residual.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        y, a = ctx.saved_tensors
        grad = grad.reshape(-1, ctx.n * y.shape[-1]).contiguous()
        dy, da = torch.empty_like(y), torch.empty_like(a)
        if grad.shape[0]:
            grid = _grid_or_fixed(grad.shape[0])
            block = triton.next_power_of_2(y.shape[-1])
            _combine_bwd_dy[(grid,)](
                grad, y, a, dy, grad.shape[0], y.shape[-1], ctx.n, block, grid, enable_fp_fusion=False
            )
            da_sums = torch.empty((grad.shape[0], 64), device=y.device, dtype=torch.float32)
            _combine_bwd_da[(grid,)](
                grad, y, da_sums, grad.shape[0], y.shape[-1], ctx.n, block, grid, block == y.shape[-1]
            )
            da.copy_(da_sums[:, : ctx.n])
        sr, sy, sa = ctx.shapes
        return grad.reshape(sr), dy.reshape(sy), da.reshape(sa), None


def custom_op_available() -> bool:
    """The XMLIR ``hc_combine_fwd/_bwd`` kernels (XPU3 device code)."""
    ops = getattr(torch.ops, "custom_ops", None)
    return ops is not None and hasattr(ops, "hc_combine_fwd") and hasattr(ops, "hc_combine_bwd")


class _CustomCombine(torch.autograd.Function):
    """Same contract as ``_Combine`` on the XMLIR device kernels.

    ``out = residual + inject * output`` and its three gradients are computed
    in fp32 with separate multiply / add rounding; the forward is bitwise
    equal to the eager expression for bf16 and fp32 (fp16 differs only on
    exact rounding ties).
    """

    @staticmethod
    def forward(ctx, residual: torch.Tensor, output: torch.Tensor, inject: torch.Tensor, n: int) -> torch.Tensor:
        r = residual.reshape(-1, residual.shape[-1]).contiguous()
        x = output.reshape(-1, output.shape[-1]).contiguous()
        a = inject.reshape(-1, n).contiguous()
        result = torch.ops.custom_ops.hc_combine_fwd(r, x, a, n)
        ctx.save_for_backward(x, a)
        ctx.n = n
        ctx.shapes = residual.shape, output.shape, inject.shape
        return result.reshape(residual.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        x, a = ctx.saved_tensors
        grad = grad.reshape(-1, ctx.n * x.shape[-1]).contiguous()
        dx, da = torch.ops.custom_ops.hc_combine_bwd(grad, x, a, ctx.n)
        sr, sy, sa = ctx.shapes
        return grad.reshape(sr), dx.reshape(sy), da.reshape(sa), None


def combine(residual: torch.Tensor, output: torch.Tensor, inject: torch.Tensor, n: int) -> torch.Tensor:
    if custom_op_available():
        return _CustomCombine.apply(residual, output, inject, n)
    return _Combine.apply(residual, output, inject, n)
