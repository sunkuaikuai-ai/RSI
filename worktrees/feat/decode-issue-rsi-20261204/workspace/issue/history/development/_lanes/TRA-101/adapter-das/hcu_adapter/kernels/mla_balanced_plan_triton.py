# SPDX-License-Identifier: Apache-2.0
"""Balance the qualified H64 sparse decode plan over 64 native parts."""

import triton
import triton.language as tl

from .mla_native_plan_triton import _fresh_native_plan


@triton.jit
def balanced_native_plan(Main, Extra, Plan, Splits, ROWS: tl.constexpr,
                         EXTRA_WIDTH: tl.constexpr, LANES: tl.constexpr,
                         SPLIT_LANES: tl.constexpr):
    row = tl.arange(0, LANES)
    main = tl.load(Main + row, row < ROWS, other=0)
    extra = tl.load(Extra + row, row < ROWS, other=0)
    # Only redistribute when all rows occupy the full tile count in both
    # banks. Padding and variable-length tile counts use the prior planner.
    full_tiles = ((main > 64) & (main <= 128)
                  & (extra > EXTRA_WIDTH - 64) & (extra <= EXTRA_WIDTH))
    if tl.sum(((row < ROWS) & ~full_tiles).to(tl.int32), 0) == 0:
        tiles: tl.constexpr = 2 + EXTRA_WIDTH // 64
        total: tl.constexpr = ROWS * tiles
        parts: tl.constexpr = min(64, total)

        # Divide the flattened row/tile space at floor(part * total / parts).
        part = tl.arange(0, 64)
        active = part < parts
        begin = part * total // parts
        end = (part + 1) * total // parts
        first, last = begin // tiles, (end - 1) // tiles
        first_block, last_block = begin % tiles, (end - 1) % tiles + 1
        row_begin_part = tl.cdiv((first * tiles + 1) * parts, total) - 1
        first_split = (first_block != 0) | ((first == last) & (last_block != tiles))
        last_split = (last_block != tiles) | ((first == last) & (first_block != 0))

        offset = tl.arange(0, 8)
        fields = tl.where(offset[None, :] == 0, tl.where(active, first, ROWS)[:, None], 0)
        fields = tl.where(offset[None, :] == 1, tl.where(active, last, ROWS - 1)[:, None], fields)
        fields = tl.where(offset[None, :] == 2, tl.where(active, first_block, 0)[:, None], fields)
        fields = tl.where(offset[None, :] == 3, tl.where(active, last_block, tiles)[:, None], fields)
        fields = tl.where(offset[None, :] == 4, tl.where(active, part - row_begin_part, 0)[:, None], fields)
        fields = tl.where(offset[None, :] == 5, (active & first_split).to(tl.int32)[:, None], fields)
        fields = tl.where(offset[None, :] == 6, (active & last_split).to(tl.int32)[:, None], fields)
        tl.store(Plan + part[:, None] * 8 + offset[None, :], fields)

        row = tl.arange(0, SPLIT_LANES)
        # Internal part boundaries add one partial per row. Exact row
        # boundaries add none. All part starts are distinct (total >= parts).
        internal_cuts = (tl.cdiv((row + 1) * tiles * parts, total)
                         - tl.cdiv((row * tiles + 1) * parts, total))
        splits = row + tl.cumsum(internal_cuts, 0) - internal_cuts
        tl.store(Splits + row, splits, row <= ROWS)
    else:
        _fresh_native_plan(Main, Extra, Plan, Splits, ROWS, True, LANES, SPLIT_LANES)
