# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""QSA computation helpers; no model-method installation."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask

from relax.models.qwen3_8.ops.qsa_selector import _grid_or_fixed


_BLOCK_SIZE = 128


@triton.jit(do_not_specialize=["sequence_length", "blocks_per_row", "bytes_per_row", "query_length"])
def _classify_blocks(
    doc_ids,
    positions,
    selected_bits,
    query_flags,
    sequence_length,
    blocks_per_row,
    bytes_per_row,
    block_size: tl.constexpr,
    ratio: tl.constexpr,
    query_ids,
    query_length,
    local_query: tl.constexpr,
    GRID: tl.constexpr,
):
    # Stage 1 of the block classifier: one program strides over block pairs
    # (the XPU backend recompiles for every distinct grid) and classifies the
    # queries of a pair as lanes. Every access in the loop is a vector access:
    # a scalar store per iteration costs about 2 us on XPU3 because it drains
    # the loop, and tt.reduce cannot be legalized inside the loop, so the
    # per-query results go to query_flags and _reduce_block_flags reduces
    # them. Lane value: bit 0 = an admitted key, bit 1 = a visible key that is
    # not admitted or a causally truncated key, bit 2 = mixed documents,
    # bit 3 = incomplete Q or KV tile. A tensor defined before a runtime `if`
    # must not be reassigned inside it on XPU3, so each branch defines the
    # lane value.
    pairs = tl.cdiv(query_length, block_size) * blocks_per_row
    lane = tl.arange(0, block_size)
    for pair in tl.range(tl.program_id(0), pairs, GRID):
        query_blocks = tl.cdiv(query_length, block_size)
        batch = pair // (query_blocks * blocks_per_row)
        query_block = pair // blocks_per_row % query_blocks
        key_block = pair % blocks_per_row
        query_start = query_block * block_size
        key_start = key_block * block_size
        local_query_start = query_start
        local_query_end = tl.minimum(query_start + block_size, query_length) - 1
        query_end = local_query_end
        if local_query:
            query_start = tl.load(query_ids + local_query_start)
            query_end = tl.load(query_ids + local_query_end)
        key_end = tl.minimum(key_start + block_size, sequence_length) - 1
        if key_start <= query_end:
            q_first_doc = tl.load(doc_ids + batch * sequence_length + query_start)
            q_last_doc = tl.load(doc_ids + batch * sequence_length + query_end)
            k_first_doc = tl.load(doc_ids + batch * sequence_length + key_start)
            k_last_doc = tl.load(doc_ids + batch * sequence_length + key_end)
            if q_first_doc <= k_last_doc and k_first_doc <= q_last_doc:
                if q_first_doc != q_last_doc or k_first_doc != k_last_doc:
                    lane_bits = tl.full((block_size,), 4, tl.int32)
                elif q_first_doc == k_first_doc:
                    key_first_position = tl.load(positions + batch * sequence_length + key_start)
                    key_last_position = tl.load(positions + batch * sequence_length + key_end)
                    first_group = key_first_position // ratio
                    last_group = key_last_position // ratio
                    query_index = local_query_start + lane
                    valid_query = query_index <= local_query_end
                    if local_query:
                        query_index = tl.load(query_ids + tl.minimum(query_index, query_length - 1))
                    query_position = tl.load(
                        positions + batch * sequence_length + tl.minimum(query_index, sequence_length - 1)
                    )
                    tail_group = (query_position + 1) // ratio
                    # For one query the visible groups are the prefix
                    # [first_group, gmax]; a group is admitted when its selection
                    # bit is set or it lies in the causal tail
                    # (group >= tail_start // ratio). Scalar bit-range tests
                    # replace reductions: "some visible group is admitted" is a
                    # comparison against the tail or a non-zero bit test over at
                    # most 5 selection bytes, and "some visible group is not
                    # admitted" is a bit test over the range below the tail.
                    gmax = tl.minimum(last_group, query_position // ratio)
                    visible = valid_query & (gmax >= first_group)
                    below_tail = tl.minimum(gmax, tail_group - 1)
                    seen = tl.zeros((block_size,), tl.int32)
                    unselected = tl.zeros((block_size,), tl.int32)
                    byte_limit = tl.maximum(bytes_per_row - 1, 0)
                    # A 128-key block spans 32 groups, i.e. at most 5 selection bytes.
                    row = selected_bits + (batch * sequence_length + query_index) * bytes_per_row
                    for byte_offset in tl.static_range(0, 5):
                        byte_index = first_group // 8 + byte_offset
                        low = tl.maximum(first_group - byte_index * 8, 0)
                        count = tl.maximum(tl.minimum(gmax - byte_index * 8, 7) - low + 1, 0)
                        visible_mask = (byte_index <= gmax // 8).to(tl.int32) * (((1 << count) - 1) << low)
                        in_tail = (byte_index <= gmax // 8) & (below_tail >= first_group)
                        in_tail &= byte_index <= below_tail // 8
                        count_tail = tl.maximum(tl.minimum(below_tail - byte_index * 8, 7) - low + 1, 0)
                        tail_mask = in_tail.to(tl.int32) * (((1 << count_tail) - 1) << low)
                        byte = tl.load(row + tl.minimum(byte_index, byte_limit)).to(tl.int32)
                        seen |= byte & visible_mask
                        unselected |= (~byte) & tail_mask
                    has_pair = visible & ((gmax >= tail_group) | ((seen & 255) != 0))
                    # A query that cannot see the whole key block keeps the tile partial.
                    truncated = valid_query & (key_last_position > query_position)
                    not_full = truncated | (visible & ((unselected & 255) != 0))
                    short_query_tile = local_query_end - local_query_start + 1 < block_size
                    short_tile = short_query_tile | (key_end - key_start + 1 < block_size)
                    lane_bits = has_pair.to(tl.int32) | (not_full.to(tl.int32) << 1) | tl.where(short_tile, 8, 0)
                else:
                    lane_bits = tl.full((block_size,), 0, tl.int32)
            else:
                lane_bits = tl.full((block_size,), 0, tl.int32)
        else:
            lane_bits = tl.full((block_size,), 0, tl.int32)
        tl.store(query_flags + pair * block_size + lane, lane_bits)


@triton.jit
def _reduce_block_flags(query_flags, flags, block_size: tl.constexpr):
    # Stage 2 of the block classifier: one program per block pair and no loop,
    # so the lane reductions are legal. 0 = no admitted key, 1 = partial,
    # 2 = full; create_block_mask treats an incomplete Q or KV tile as partial
    # even when every in-range token pair is admitted.
    pair = tl.program_id(0)
    query = tl.load(query_flags + pair * block_size + tl.arange(0, block_size))
    has_pair = tl.max(query & 1, 0)
    not_full = tl.max((query >> 1) & 1, 0)
    result = tl.where(has_pair > 0, tl.where(not_full > 0, 1, 2), 0)
    result = tl.where(tl.max((query >> 2) & 1, 0) > 0, 1, result)
    result = tl.where(tl.max((query >> 3) & 1, 0) > 0, tl.minimum(result, 1), result)
    tl.store(flags + pair, result)


@triton.jit(do_not_specialize=["blocks_per_row"])
def _pack_block_indices(
    flags,
    partial_counts,
    partial_indices,
    full_counts,
    full_indices,
    blocks_per_row,
    scan_width: tl.constexpr,
):
    # XPU3 does not honour masked stores (the compacted ids came from the wrong
    # lanes), masked loads read garbage on masked lanes and a reduction below
    # 64 lanes is miscompiled. The row is padded to 64 lanes, loaded through a
    # clamped unmasked address, and every lane stores: selected lanes at their
    # prefix offset, the others in the padding column of the index buffers
    # (which have blocks_per_row + 1 columns).
    row = tl.program_id(0)
    columns = tl.arange(0, scan_width)
    valid = columns < blocks_per_row
    block_flags = tl.load(flags + row * blocks_per_row + tl.minimum(columns, blocks_per_row - 1))
    partial = (block_flags == 1) & valid
    full = (block_flags == 2) & valid
    partial_offsets = tl.cumsum(partial.to(tl.int32), 0) - 1
    full_offsets = tl.cumsum(full.to(tl.int32), 0) - 1
    tl.store(partial_counts + row, tl.sum(partial.to(tl.int32), 0))
    tl.store(full_counts + row, tl.sum(full.to(tl.int32), 0))
    stride = blocks_per_row + 1
    tl.store(
        partial_indices + row * stride + tl.where(partial, partial_offsets, blocks_per_row),
        tl.where(partial, columns, 0),
    )
    tl.store(
        full_indices + row * stride + tl.where(full, full_offsets, blocks_per_row),
        tl.where(full, columns, 0),
    )


def classify_blocks(selection: Any, flags: Tensor, sequence_length: int, query_ids: Tensor | None = None) -> None:
    """Classify every 128x128 query/key tile into ``flags``.

    ``flags`` is ``(batch, query blocks, key blocks)`` (or without the batch
    axis) and receives 0 for no admitted key, 1 for a partially admitted tile
    and 2 for a fully admitted tile. Runs both classifier stages; callers must
    not launch ``_classify_blocks`` alone because it only produces per-query
    lane flags.
    """
    batch_size, query_blocks, blocks_per_row = (1, *flags.shape[-2:]) if flags.dim() == 2 else flags.shape
    query_length = sequence_length if query_ids is None else query_ids.numel()
    pairs = batch_size * query_blocks * blocks_per_row
    grid = _grid_or_fixed(pairs)
    query_flags = torch.empty((pairs, _BLOCK_SIZE), device=flags.device, dtype=torch.int32)
    _classify_blocks[(grid,)](
        selection.doc_ids,
        selection.positions,
        selection.selected_bits,
        query_flags,
        sequence_length,
        blocks_per_row,
        selection.bits_per_row,
        _BLOCK_SIZE,
        selection.compress_ratio,
        query_ids,
        query_length,
        query_ids is not None,
        grid,
    )
    _reduce_block_flags[(pairs,)](query_flags, flags, _BLOCK_SIZE)


def _build_sparse_block_mask(
    selection: Any, mask_mod, sequence_length: int, query_ids: Tensor | None = None
) -> BlockMask:
    """Return a full-width BlockMask; partial blocks keep the original
    mask_mod."""
    batch_size, selected_length = selection.positions.shape
    if selected_length != sequence_length:
        raise ValueError("QSA selection length differs from the attention length")
    blocks_per_row = triton.cdiv(sequence_length, _BLOCK_SIZE)
    query_length = sequence_length if query_ids is None else query_ids.numel()
    query_blocks = triton.cdiv(query_length, _BLOCK_SIZE)
    batch_size = selection.positions.shape[0]
    flags = torch.empty(
        (batch_size, query_blocks, blocks_per_row), device=selection.positions.device, dtype=torch.uint8
    )
    classify_blocks(selection, flags, sequence_length, query_ids)
    shape = (batch_size, 1, query_blocks)
    partial_counts = torch.empty(shape, device=flags.device, dtype=torch.int32)
    full_counts = torch.empty_like(partial_counts)
    # One padding column per row (see _pack_block_indices); BlockMask reads only
    # the first count entries of each row.
    index_shape = (*shape, blocks_per_row + 1)
    partial_indices = torch.zeros(index_shape, device=flags.device, dtype=torch.int32)
    full_indices = torch.zeros_like(partial_indices)
    _pack_block_indices[(batch_size * query_blocks,)](
        flags,
        partial_counts,
        partial_indices,
        full_counts,
        full_indices,
        blocks_per_row,
        max(64, triton.next_power_of_2(blocks_per_row)),
    )
    return BlockMask.from_kv_blocks(
        partial_counts,
        partial_indices,
        full_counts,
        full_indices,
        BLOCK_SIZE=_BLOCK_SIZE,
        mask_mod=mask_mod,
        seq_lengths=(query_length, sequence_length),
        compute_q_blocks=True,
    )
