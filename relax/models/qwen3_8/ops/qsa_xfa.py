# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Vendor fused QSA attention backend (``xfa``).

Hands the 128x128 block plan built by ``qsa_fused_attention.build_plan`` to the
fused kernels registered by torch_xmlir (``torch.ops.custom_ops.
qsa_fused_attention_*``), which wrap ``baidu::xpu::xfa_torch::qsa_fused_*``.
The frozen R=4 bitset contract is the one the Triton kernels consume, so a run
moves between the two by changing ``RELAX_QWEN38_QSA_FUSED_ATTENTION`` alone.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from relax.models.qwen3_8.ops import qsa_fused_attention as base


_OPS = (
    "qsa_fused_attention_fwd",
    "qsa_fused_attention_delta",
    "qsa_fused_attention_bwd_dq",
    "qsa_fused_attention_bwd_dkv",
)


def _ops():
    """The four fused custom ops, or ``None`` when torch_xmlir lacks them."""
    try:
        import torch_xmlir  # noqa: F401
    except ImportError:
        return None
    ops = torch.ops.custom_ops
    # Lazy op namespaces do not list their entries; hasattr triggers the lookup.
    return ops if all(hasattr(ops, name) for name in _OPS) else None


class _XfaFusedAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        positions: Tensor,
        doc_ids: Tensor,
        plan,
        scale,
        save_residual,
    ):
        ops = torch.ops.custom_ops
        out, lse, residual = ops.qsa_fused_attention_fwd(
            query,
            key,
            value,
            positions,
            doc_ids,
            plan.bits32,
            plan.kv_counts,
            plan.kv_indices,
            scale,
            plan.ratio,
            base._BLOCK,
            save_residual,
        )
        ctx.save_for_backward(query, key, value, positions, doc_ids, out, residual, lse)
        ctx.plan = plan
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor):
        query, key, value, positions, doc_ids, out, residual, lse = ctx.saved_tensors
        if residual is None:
            raise RuntimeError("QSA backward requires the saved output residual")
        ops = torch.ops.custom_ops
        plan = ctx.plan
        grad_output = grad_output.contiguous()
        delta = ops.qsa_fused_attention_delta(out, residual, grad_output)
        dq = ops.qsa_fused_attention_bwd_dq(
            query,
            key,
            value,
            grad_output,
            lse,
            delta,
            positions,
            doc_ids,
            plan.bits32,
            plan.kv_counts,
            plan.kv_indices,
            ctx.scale,
            plan.ratio,
            base._BLOCK,
        )
        dk, dv = ops.qsa_fused_attention_bwd_dkv(
            query,
            key,
            value,
            grad_output,
            lse,
            delta,
            positions,
            doc_ids,
            plan.bits32,
            plan.query_counts,
            plan.query_indices,
            ctx.scale,
            plan.ratio,
            base._BLOCK,
        )
        return dq, dk, dv, None, None, None, None, None


build_plan = base.build_plan


def qsa_fused_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    selection: Any,
    plan: base.QSAFusedPlan,
    query_ids: Tensor | None,
    scale: float,
) -> Tensor:
    """Sparse QSA attention over packed THD ``[t, h, d]`` tensors."""
    if query_ids is not None:
        raise ValueError("The xfa backend attends with every packed query")
    if query.shape[0] != plan.q_len:
        raise ValueError("Fused QSA plan was built for a different local query length")
    # autograd.Function.forward runs under no_grad, so the residual request
    # has to be decided here: the kernel only emits it when a backward follows.
    save_residual = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value))
    return _XfaFusedAttention.apply(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        selection.positions.view(-1).to(torch.int32),
        selection.doc_ids.view(-1).to(torch.int32),
        plan,
        scale,
        save_residual,
    )


def supports(selection, query: Tensor, key: Tensor, sparse_backend: str) -> bool:
    """The bitset contract of the Triton kernel, plus a single packed row whose
    queries are the keys (the kernel reads no query ids)."""
    return (
        _ops() is not None
        and base.supports(selection, query, key, sparse_backend)
        and query.shape[0] == key.shape[0]
        and query.dtype in (torch.float32, torch.bfloat16, torch.float16)
    )
