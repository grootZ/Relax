# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Stage-one vendor QSA attention backend (``xmlir``).

Translates the Relax R=4 bitset selection into the block form consumed by the
gather-style ``torch.ops.custom_ops.qsa_sparse_attention_fwd/bwd``: one flat
block table over the packed documents, ``lo/hi`` the causal token window of
every query, ``sel`` the selected groups plus each query's partial tail group.
Kept as the reference for the block-routed ``xfa`` backend; its cost grows
with the number of selected keys per query, so it is slower than
FlexAttention at the current selection density.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from relax.models.qwen3_8.ops import qsa_fused_attention as base


def _ops():
    """The two gather-style custom ops, or ``None`` when torch_xmlir lacks
    them."""
    try:
        import torch_xmlir  # noqa: F401
    except ImportError:
        return None
    ops = torch.ops.custom_ops
    # Lazy op namespaces do not list their entries; hasattr triggers the lookup.
    return ops if hasattr(ops, "qsa_sparse_attention_fwd") and hasattr(ops, "qsa_sparse_attention_bwd") else None


@dataclass(frozen=True)
class XmlirPlan:
    """Routing metadata in the vendor block form; depends only on the
    selection."""

    sel: Tensor
    lo: Tensor
    hi: Tensor
    block_first: Tensor
    block_last: Tensor
    ratio: int
    q_len: int


def build_plan(selection, sequence_length: int, query_ids: Tensor | None = None) -> XmlirPlan:
    """Lay the documents' R-sized groups out one after another and mark, per
    query, the groups its bitset selected plus the partial group it ends."""
    if query_ids is not None:
        raise ValueError("The xmlir backend attends with every packed query")
    if selection.positions.numel() != sequence_length:
        raise ValueError("QSA selection length differs from the attention length")
    device = selection.positions.device
    ratio = selection.compress_ratio
    doc_ids = selection.doc_ids.view(-1)
    positions = selection.positions.view(-1).long()
    bits_per_row = selection.bits_per_row

    # Document spans: every document appends ceil(len / ratio) groups.
    starts = torch.ones(sequence_length, device=device, dtype=torch.bool)
    starts[1:] = doc_ids[1:] != doc_ids[:-1]
    start_idx = starts.nonzero().flatten()
    lengths = torch.diff(torch.cat([start_idx, torch.tensor([sequence_length], device=device)]))
    groups = (lengths + ratio - 1) // ratio
    first_group = torch.cumsum(groups, 0) - groups
    blocks = int(groups.sum())

    # block_first / block_last are absolute token ranges of each group.
    width = int(groups.max())
    local_group = torch.arange(width, device=device)
    in_doc = local_group[None, :] < groups[:, None]
    doc_start = start_idx[:, None].expand(-1, width)
    block_first = (doc_start + local_group[None, :] * ratio)[in_doc]
    block_last = torch.minimum(block_first + ratio - 1, (doc_start + lengths[:, None] - 1)[in_doc])

    # Per token: first group of its document and the group count of that document.
    col_base = torch.repeat_interleave(first_group, lengths)
    doc_groups = torch.repeat_interleave(groups, lengths)
    lo = torch.repeat_interleave(start_idx, lengths)
    hi = lo + positions

    # sel[t, col_base[t] + g] = bit g of row t; rows never set bits past their document.
    columns = torch.arange(blocks, device=device)
    group = columns[None, :] - col_base[:, None]
    in_range = (group >= 0) & (group < doc_groups[:, None])
    byte = torch.where(in_range, group // 8, 0).clamp_(max=bits_per_row - 1)
    gathered = selection.selected_bits.view(-1, bits_per_row).gather(1, byte)
    sel = (((gathered >> (group % 8)) & 1) == 1) & in_range
    # The partial group a query ends in is always admitted; hi clips it to the query.
    tail = (((positions + 1) % ratio != 0)[:, None]) & (group == ((positions + 1) // ratio)[:, None])
    sel = (sel | tail).to(torch.uint8)
    return XmlirPlan(sel, lo.to(torch.int32), hi.to(torch.int32), block_first, block_last, ratio, sequence_length)


class _XmlirSparseAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, query: Tensor, key: Tensor, value: Tensor, plan: XmlirPlan, scale: float):
        out, lse, indices, counts = torch.ops.custom_ops.qsa_sparse_attention_fwd(
            query,
            key,
            value,
            plan.sel,
            plan.lo,
            plan.hi,
            plan.block_first,
            plan.block_last,
            scale,
            plan.ratio,
        )
        ctx.save_for_backward(query, key, value, out, lse, indices, counts)
        ctx.plan = plan
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor):
        query, key, value, out, lse, indices, counts = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        dq, dk, dv = torch.zeros_like(query), torch.zeros_like(key), torch.zeros_like(value)
        torch.ops.custom_ops.qsa_sparse_attention_bwd(
            grad_output,
            query,
            key,
            value,
            out,
            lse,
            indices,
            ctx.scale,
            ctx.plan.ratio,
            valid_len=counts,
            dq=dq,
            dk=dk,
            dv=dv,
        )
        return dq, dk, dv, None, None


def qsa_fused_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    selection: Any,
    plan: XmlirPlan,
    query_ids: Tensor | None,
    scale: float,
) -> Tensor:
    """Sparse QSA attention over packed THD ``[t, h, d]`` tensors."""
    if query.shape[0] != plan.q_len:
        raise ValueError("QSA plan was built for a different query length")
    return _XmlirSparseAttention.apply(query.contiguous(), key.contiguous(), value.contiguous(), plan, scale)


def supports(selection, query: Tensor, key: Tensor, sparse_backend: str) -> bool:
    return (
        _ops() is not None and base.supports(selection, query, key, sparse_backend) and query.shape[0] == key.shape[0]
    )
