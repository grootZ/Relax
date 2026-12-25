# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""QSA computation helpers; no model-method installation."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch import Tensor

# 12 clusters x 64 cores on XPU3; see _grid_or_fixed.
_XPU_FIXED_GRID = 768
# Widest 1-D tile that stays fast for the selector's per-row chunks on XPU3.
_SCORE_BLOCK = 2048


def _grid_or_fixed(programs: int) -> int:
    """Launch grid for a kernel whose programs stride over ``programs`` items.

    The XPU Triton backend keys its compile cache on the concrete grid, so a
    data-dependent grid recompiles the kernel on nearly every call. Pin one
    full-device grid there and let each program loop over its items; other
    backends keep the exact one-item-per-program grid.
    """
    try:
        if triton.runtime.driver.active.get_current_target().backend == "xpu":
            return _XPU_FIXED_GRID
    except Exception:  # noqa: BLE001 - driver not yet initialized: keep the exact grid
        pass
    return programs


@triton.jit
def _score_tile(scores, output, base, col, columns, visible, out_base, scale: tl.constexpr, BLOCK: tl.constexpr, CLAMP: tl.constexpr):
    # XPU3 mis-evaluates `(offsets // columns) < rows` on some lanes and drops
    # the stores of later loop iterations after a masked access, so out-of-range
    # lanes are clamped instead of masked. Clamping slows every load down
    # several times on XPU3, hence the separate unclamped path for full chunks.
    if CLAMP:
        col = tl.minimum(col, columns - 1)
    base = base + col
    a = tl.load(scores + base)
    b = tl.load(scores + base + columns)
    c = tl.load(scores + base + 2 * columns)
    d = tl.load(scores + base + 3 * columns)
    # ATen adds the reduction identity +0 to each head, normalizing -0.
    a = tl.where(a <= 0, 0.0, a)
    b = tl.where(b <= 0, 0.0, b)
    c = tl.where(c <= 0, 0.0, c)
    d = tl.where(d <= 0, 0.0, d)
    # Match ATen's sequential H=4 reduction and scalar-divide reciprocal multiply.
    value = ((a + b) + c) + d
    # The int flag keeps this where cheap on XPU3: folded directly into the
    # comparison it doubles the kernel time when combined with the clamps.
    admitted = (col < visible).to(tl.int32)
    value = tl.where(admitted != 0, value * scale, float("-inf"))
    tl.store(output + out_base + tl.arange(0, BLOCK), value)


# Pointer arguments are not specialized either: the selector is called on differently
# aligned slices (`positions[start:end]`, `selected[start:end]`), and every distinct
# 16-byte divisibility pattern would be a new compile on XPU3.
@triton.jit(do_not_specialize=["scores", "positions", "output", "columns", "rows"])
def _score_kernel(
    scores,
    positions,
    output,
    columns,
    rows,
    ratio: tl.constexpr,
    scale: tl.constexpr,
    BLOCK: tl.constexpr,
    GRID: tl.constexpr,
):
    # One item is one BLOCK-wide column chunk of one row, so `row`, the head
    # strides and `visible` are scalars and every load is contiguous. The grid
    # is fixed (see _grid_or_fixed) and each program strides over the rows.
    per_row = (columns + BLOCK - 1) // BLOCK
    for row in tl.range(tl.program_id(0), rows, GRID):
        # XPU3 cannot extend a vector operand to i64; positions fit in int32.
        visible = (tl.load(positions + row).to(tl.int32) + 1) // ratio
        base = row * 4 * columns
        out_base = row * per_row * BLOCK
        for chunk in tl.range(0, columns // BLOCK):
            col = chunk * BLOCK + tl.arange(0, BLOCK)
            _score_tile(scores, output, base, col, columns, visible, out_base + chunk * BLOCK, scale, BLOCK, CLAMP=False)
        # The single tail chunk per row; an empty loop when BLOCK divides columns.
        for chunk in tl.range(columns // BLOCK, per_row):
            col = chunk * BLOCK + tl.arange(0, BLOCK)
            _score_tile(scores, output, base, col, columns, visible, out_base + chunk * BLOCK, scale, BLOCK, CLAMP=True)


def score_postprocess(scores: Tensor, positions: Tensor, ratio: int, dim: int) -> Tensor:
    rows, heads, columns = scores.shape
    assert heads == 4 and scores.dtype == torch.float32 and scores.is_contiguous()
    # A 2048-lane tile is the fastest 1-D width measured on XPU3 for this shape.
    per_row = triton.cdiv(columns, _SCORE_BLOCK)
    scratch = torch.empty(rows * per_row * _SCORE_BLOCK, device=scores.device, dtype=torch.float32)
    grid = _grid_or_fixed(rows)
    _score_kernel[(grid,)](
        scores, positions, scratch, columns, rows, ratio, 1.0 / math.sqrt(dim), _SCORE_BLOCK, grid, enable_fp_fusion=False
    )
    result = scratch.view(rows, per_row * _SCORE_BLOCK)
    if per_row * _SCORE_BLOCK == columns:
        return result
    return result[:, :columns].clone()


@triton.jit(do_not_specialize=["scores", "positions", "output", "rows", "columns", "nbytes"])
def _pack_all_candidates_kernel(
    scores,
    positions,
    output,
    rows,
    columns,
    nbytes,
    ratio: tl.constexpr,
    scale: tl.constexpr,
    BLOCK: tl.constexpr,
    GRID: tl.constexpr,
):
    # XPU3 rejects i64 vector offsets and scalar/vector encoding mixes, so all
    # offsets stay in i32; the launcher guards the int32 range.
    tiles = (nbytes + BLOCK - 1) // BLOCK
    # One item covers ROWS rows x BLOCK bytes with 512-lane tiles: XPU3 pays
    # ~0.2 us per DMA run, so the former 64-lane x 32-load item was run-bound.
    # Rows beyond the end are clamped and never selected. 2-D reductions are
    # not allowed here (silently wrong inside a loop), so each output bit is
    # still one strided pass, now 512 lanes wide.
    ROWS: tl.constexpr = 512 // BLOCK
    lanes = tl.arange(0, 512)
    local_row = lanes // BLOCK
    byte_lane = lanes % BLOCK
    for index in tl.range(tl.program_id(0), (rows + ROWS - 1) // ROWS * tiles, GRID):
        first_row = (index // tiles) * ROWS
        byte_start = (index % tiles) * BLOCK
        row = tl.minimum(first_row + local_row, rows - 1)
        byte = byte_start + byte_lane
        visible = (tl.load(positions + tl.minimum(first_row, rows - 1) + local_row).to(tl.int32) + 1) // ratio
        row_ok = (first_row + local_row) < rows
        result = tl.zeros((512,), tl.int32)
        for bit in tl.static_range(8):
            col = byte * 8 + bit
            valid = (col < columns) & (byte_start * 8 < columns) & row_ok
            base = row * 4 * columns + tl.minimum(col, columns - 1)
            a = tl.load(scores + base)
            b = tl.load(scores + base + columns)
            c = tl.load(scores + base + 2 * columns)
            d = tl.load(scores + base + 3 * columns)
            a = tl.where(a <= 0, 0.0, a)
            b = tl.where(b <= 0, 0.0, b)
            c = tl.where(c <= 0, 0.0, c)
            d = tl.where(d <= 0, 0.0, d)
            value = (((a + b) + c) + d) * scale
            finite = (tl.abs(value) != float("inf")) & (value == value)
            selected = valid & (col < visible) & finite
            result += selected.to(tl.int32) << bit
        tl.store(output + index * 512 + lanes, result.to(tl.uint8))


def pack_all_candidates(scores: Tensor, positions: Tensor, ratio: int, dim: int, output: Tensor) -> None:
    """Fuse score processing and packing when TopK retains every candidate."""
    rows, heads, columns = scores.shape
    assert heads == 4 and scores.dtype == torch.float32 and scores.is_contiguous()
    nbytes = output.shape[1]
    if rows == 0 or nbytes == 0:
        return
    # Vector offsets are computed in i32 (see the kernel); scores is rows*4*columns f32.
    if rows * 4 * columns >= 2**31 or rows * nbytes >= 2**31:
        raise ValueError(f"pack_all_candidates offsets exceed int32: rows={rows}, columns={columns}, nbytes={nbytes}")
    tiles = triton.cdiv(nbytes, 64)
    row_groups = (rows + 7) // 8
    scratch = torch.empty(row_groups * tiles * 512, device=output.device, dtype=torch.uint8)
    grid = _grid_or_fixed(row_groups * tiles)
    _pack_all_candidates_kernel[(grid,)](
        scores, positions, scratch, rows, columns, nbytes, ratio, 1.0 / math.sqrt(dim), 64, grid, enable_fp_fusion=False
    )
    output.copy_(scratch.view(row_groups, tiles, 8, 64).permute(0, 2, 1, 3).reshape(row_groups * 8, tiles * 64)[:rows, :nbytes])


@triton.jit
def _topk_mask(keys, valid, k: tl.constexpr):
    # Search ordered uint32 keys from the most significant bit. An exact count
    # can stop between adjacent scores: the chosen set already contains k IDs.
    threshold = tl.full((), 0, tl.uint32)
    shift = 31
    count = -1
    while (shift >= 0) & (count != k):
        proposed = threshold | (tl.full((), 1, tl.uint32) << shift)
        count = tl.sum((valid & (keys >= proposed)).to(tl.int32), 0)
        threshold = tl.where(count >= k, proposed, threshold)
        shift -= 1
    if count == k:
        chosen = valid & (keys >= threshold)
    else:
        # Match ATen CUDA radix TopK: fill cutoff ties in original column order.
        greater = valid & (keys > threshold)
        equal = valid & (keys == threshold)
        remaining = k - tl.sum(greater.to(tl.int32), 0)
        chosen = greater | (equal & (tl.cumsum(equal.to(tl.int32), 0) <= remaining))
    return chosen


@triton.jit(do_not_specialize=["columns", "nbytes"])
def _score_topk_pack_kernel(
    scores,
    positions,
    output,
    columns,
    nbytes,
    ratio: tl.constexpr,
    scale: tl.constexpr,
    k: tl.constexpr,
    BLOCK: tl.constexpr,
    BYTES: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < columns
    base = row * 4 * columns + col
    a = tl.load(scores + base, valid, other=0)
    b = tl.load(scores + base + columns, valid, other=0)
    c = tl.load(scores + base + 2 * columns, valid, other=0)
    d = tl.load(scores + base + 3 * columns, valid, other=0)
    a = tl.where(a <= 0, 0.0, a)
    b = tl.where(b <= 0, 0.0, b)
    c = tl.where(c <= 0, 0.0, c)
    d = tl.where(d <= 0, 0.0, d)
    value = (((a + b) + c) + d) * scale
    visible = (tl.load(positions + row).to(tl.int32) + 1) // ratio
    value = tl.where(col < visible, value, float("-inf"))
    if visible > k:
        # ATen TopKTypeConfig<float>: NaNs rank above +Inf; signed zeros have
        # distinct keys. Nonfinite scores consume slots BEFORE finite filtering.
        raw = value.to(tl.uint32, bitcast=True)
        keys = raw ^ tl.where((raw & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)
        keys = tl.where(value == value, keys, 0xFFFFFFFF).to(tl.uint32)
        keys = tl.where(valid, keys, 0)
        chosen = _topk_mask(keys, valid, k)
        selected = chosen & (keys > 0x007FFFFF) & (keys < 0xFF800000)
    else:
        # A row can see <=k blocks even in a wider tile. Keep its original GEMM
        # geometry, but avoid selection when all visible scores are retained.
        selected = valid & (col < visible) & (value == value) & (tl.abs(value) != float("inf"))
    grouped = tl.reshape(selected, (BLOCK // 8, 8))
    packed = tl.sum(grouped.to(tl.int32) * (1 << tl.arange(0, 8)[None, :]), 1)
    byte = tl.arange(0, BLOCK // 8)
    used = (columns + 7) // 8
    row_offset = row * nbytes
    tl.store(output + row_offset + byte, packed.to(tl.uint8), byte < used)
    padding = tl.arange(0, BYTES)
    tl.store(output + row_offset + padding, 0, (padding >= used) & (padding < nbytes))


def score_topk_pack(scores: Tensor, positions: Tensor, ratio: int, dim: int, k: int, output: Tensor) -> None:
    """Fuse H4 score processing, exact CUDA radix selection and bitset
    packing."""
    rows, heads, columns = scores.shape
    assert heads == 4 and scores.dtype == torch.float32 and scores.is_contiguous()
    assert 0 <= k <= columns <= 32768
    if rows == 0:
        return
    if k == 0:
        output.zero_()
        return
    _score_topk_pack_kernel[(rows,)](
        scores,
        positions,
        output,
        columns,
        output.shape[1],
        ratio,
        1.0 / math.sqrt(dim),
        k,
        max(8, triton.next_power_of_2(columns)),
        triton.next_power_of_2(output.shape[1]),
        num_warps=4 if columns <= 8192 else (8 if columns <= 16384 else 16),
        enable_fp_fusion=False,
    )


@triton.jit(do_not_specialize=["ids", "values", "bits", "rows", "k", "bytes"])
def _pack_scatter_kernel(ids, values, bits, rows, k, bytes, BLOCK: tl.constexpr, GRID: tl.constexpr):
    # TopK ids are unique per row, so each entry owns one one-hot byte in the
    # int64 scratch `bits` and a plain byte store suffices. XPU3 executes
    # atomics at a few million per second (a 262k-atomic call took ~65 ms), and
    # it silently drops the accumulate of a lane that several loop iterations
    # select, so neither an atomic scatter nor a per-byte select reduction
    # works here. One item scatters ROWS rows of k entries (BLOCK lanes per
    # row, k is walked in BLOCK steps); tail lanes and rows past the end write
    # zero bits to the row's 64-byte padding run. A scalar store is widened to
    # 64 lanes on XPU3 and would clobber neighbouring bytes.
    ROWS: tl.constexpr = 8
    raw = tl.cast(bits, tl.pointer_type(tl.uint8))
    lanes = tl.arange(0, ROWS * BLOCK)
    local_row = lanes // BLOCK
    lane = lanes % BLOCK
    for item in tl.range(tl.program_id(0), (rows + ROWS - 1) // ROWS, GRID):
        row = item * ROWS + local_row
        row_ok = row < rows
        safe_row = tl.minimum(row, rows - 1)
        for first in tl.range(0, k, BLOCK):
            j = first + lane
            index = safe_row * k + tl.minimum(j, k - 1)
            value = tl.load(values + index)
            block = tl.load(ids + index)
            valid = (j < k) & row_ok & (tl.abs(value) != float("inf")) & (value == value)
            # Chunks beyond the first would all target the same padding byte;
            # keep them apart by the chunk offset.
            target = tl.where((j < k) & row_ok, block, bytes * 8 + first + lane)
            tl.store(raw + safe_row * (bytes * 8 + 64) + target, valid.to(tl.uint8))


@triton.jit(do_not_specialize=["bits", "output", "rows", "bytes"])
def _pack_gather_kernel(bits, output, rows, bytes, CHUNK: tl.constexpr, GRID: tl.constexpr):
    # One item is one contiguous CHUNK-byte run of one row: a purely affine
    # int64 load whose every word holds the eight one-hot bytes of one output
    # byte. Row splits through `lanes // 64`, address clamps and pointer-cast
    # int64 views all lower to per-lane gathers on XPU3 (about 2.7 ns per
    # lane, 6 ms per call instead of 0.9 ms). `bytes` is a multiple of CHUNK
    # and the scratch rows are padded, so no lane is out of range.
    lanes = tl.arange(0, CHUNK)
    for item in tl.range(tl.program_id(0), rows * (bytes // CHUNK), GRID):
        runs = bytes // CHUNK
        row = item // runs
        first = (item % runs) * CHUNK
        word = tl.load(bits + row * (bytes + 8) + first + lanes)
        result = tl.zeros((CHUNK,), tl.int32)
        for bit in tl.static_range(0, 8):
            result += ((word >> (bit * 8)) & 1).to(tl.int32) << bit
        tl.store(output + row * bytes + first + lanes, result.to(tl.uint8))


def pack_topk(ids: Tensor, values: Tensor, output: Tensor) -> None:
    """Pack contiguous TopK results into the original, unpadded byte stride.

    Finite entries must have nonnegative block IDs within the output bitset.
    Scratch is private to each call, including calls on different CUDA streams.
    """
    rows, k = ids.shape
    nbytes = output.shape[1]
    if rows == 0 or nbytes == 0:
        return
    # Vector offsets are computed in i32 (see the kernel); scores is rows*4*columns f32.
    if rows * nbytes >= 2**31:
        raise ValueError(f"pack_topk offsets exceed int32: rows={rows}, nbytes={nbytes}")
    if k == 0:
        output.zero_()
        return
    # 64 bytes for one run, otherwise padded to a 512-byte run: the largest
    # affine chunk that stays fast on XPU3 (256 bytes is 1.8x slower).
    bytes_ = 64 if nbytes <= 64 else triton.cdiv(nbytes, 512) * 512
    padded_rows = (rows + 7) // 8 * 8
    bits = torch.zeros((padded_rows, bytes_ + 8), device=ids.device, dtype=torch.int64)
    padded = torch.empty((padded_rows, bytes_), device=ids.device, dtype=torch.uint8)
    grid = _grid_or_fixed(padded_rows // 8)
    _pack_scatter_kernel[(grid,)](ids, values, bits, rows, k, bytes_, 64, grid, num_ctas=1)
    _pack_gather_kernel[(grid,)](bits, padded, padded_rows, bytes_, min(512, bytes_), grid)
    output.copy_(padded[:rows, :nbytes])
