# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or
    getattr(torch.cuda.get_device_properties(0), 'gcnArchName', '').split(':')[0] != 'gfx938',
    reason='requires gfx938',
)


def test_topk_post_preserves_order_across_context_widths():
    from hcu_adapter.kernels.indexer_topk_post_triton import finish_topk

    device = 'cuda'
    for width in (1024, 32772, 131072):
        cols = torch.arange(width, device=device)
        starts = torch.tensor([width - 97, width - 513, width - 512], device=device, dtype=torch.int32)
        ends = torch.tensor([width, width, width - 512], device=device, dtype=torch.int32)
        live = (cols >= starts[:, None]) & (cols < ends[:, None])
        scores = cols.float().expand(3, -1).masked_fill(~live, -float('inf'))
        top = scores.topk(512, dim=1)
        valid = top.values != -float('inf')
        sorted_pos = top.indices.masked_fill(~valid, width).sort(dim=1).values
        expected = torch.where((ends - starts <= 512)[:, None],
                               (sorted_pos - starts[:, None]).masked_fill(sorted_pos == width, -1),
                               (top.indices - starts[:, None]).masked_fill(~valid, -1))
        result = finish_topk(top.values, top.indices, starts, ends, 512, width)
        assert torch.equal(result, expected.to(torch.int32))


@pytest.mark.parametrize('candidate_mask', [False, True])
def test_prefill_top512_preserves_multiblock_order(candidate_mask):
    from hcu_adapter.kernels.indexer_prefill_candidates_triton import select_masked_prefill_topk
    from hcu_adapter.kernels.indexer_prefill_wide_topk_triton import select_wide_prefill_topk
    from hcu_adapter.kernels.indexer_topk_post_triton import finish_topk
    # The upstream Triton mask does not compile on the CI image's Triton; the
    # oracle is its torch transcription (checked against a loop reading).
    from dsv41_candidate_mask_oracle import apply_candidate_mask

    device = 'cuda'
    generator = torch.Generator(device=device).manual_seed(314)
    rows, width = 128, 32772
    scores = torch.randn((rows, width), generator=generator, device=device)
    scores[::5].round_()
    scores[1::5].fill_(-0.0)
    scores[1::5, ::317] = 0.0
    scores[2::5, ::7] = float('nan')
    ends = torch.randint(1024, width, (rows,), generator=generator, device=device, dtype=torch.int32)
    ends[:4] = torch.tensor([0, 127, 512, width], device=device, dtype=torch.int32)
    starts = torch.zeros_like(ends)
    if not candidate_mask:
        starts[4::5] = 97
        ends[4] = width + 9
        scores.masked_fill_(torch.arange(width, device=device)[None, :] < starts[:, None], -float('inf'))
    scores.masked_fill_(torch.arange(width, device=device)[None, :] >= ends[:, None], -float('inf'))
    expected_scores = scores.clone()
    out = torch.empty((rows, 512), dtype=torch.int32, device=device)
    if candidate_mask:
        candidates = torch.randint(-1, width // 8 + 4, (rows, 2048), device=device,
                                   dtype=torch.int32, generator=generator)
        candidates[:, -1] = candidates[:, 0]
        expected_scores = apply_candidate_mask(expected_scores, starts, ends, candidates, 8)
        assert select_masked_prefill_topk(scores, ends, candidates, out, 8)
    else:
        assert select_wide_prefill_topk(scores, starts, ends, out)
    values, indices = expected_scores.topk(512, dim=1)
    expected = finish_topk(values, indices, starts, ends, 512, width)
    assert torch.equal(out, expected)


@pytest.mark.parametrize('rows,width', [
    (2, 98304), (7, 65536), (8, 65536), (16, 524288),
    (32, 262144), (64, 131072), (85, 98304), (127, 40960),
])
@pytest.mark.parametrize('bounded', [True, False])
def test_wide_prefill_top512_small_row_chunks_match_mbtopk(rows, width, bounded):
    from hcu_adapter.kernels.indexer_prefill_wide_topk_triton import select_wide_prefill_topk
    from hcu_adapter.kernels.indexer_topk_post_triton import finish_topk

    device = 'cuda'
    generator = torch.Generator(device=device).manual_seed(169 + rows + int(bounded))
    scores = torch.randn((rows, width), generator=generator, device=device)
    if rows >= 5:
        scores[::5].round_()
        scores[1::5].fill_(-0.0)
        scores[1::5, ::317] = 0.0
        scores[2::5, ::7] = float('nan')
        scores[4::5, 10:50] = -0.0
        scores[4::5, 50:120] = 0.0
        scores[4::5, 120:700] = -0.25
    else:
        scores[0, :600] = -0.0
        scores[0, 600:900] = 0.0
        scores[0, 900:910] = float('nan')
        scores[1, 10:50] = -0.0
        scores[1, 50:120] = 0.0
        scores[1, 120:700] = -0.25
    ends = torch.randint(1024, width + 1, (rows,), generator=generator, device=device, dtype=torch.int32)
    ends[0] = 0
    ends[1] = 127
    if rows >= 3:
        ends[2] = 512
    starts = torch.zeros_like(ends)
    if rows >= 4:
        starts[3] = 97
        ends[3] = width + 9
    cols = torch.arange(width, device=device)[None, :]
    scores.masked_fill_(cols < starts[:, None], -float('inf'))
    expected_scores = scores.masked_fill(cols >= ends[:, None], -float('inf'))
    if bounded:
        scores.masked_fill_(cols >= ends[:, None], float('nan'))
    else:
        scores.copy_(expected_scores)
    out = torch.empty((rows, 512), dtype=torch.int32, device=device)
    assert select_wide_prefill_topk(scores, starts, ends, out, bounded=bounded)
    values, indices = expected_scores.topk(512, dim=1)
    expected = finish_topk(values, indices, starts, ends, 512, width)
    assert torch.equal(out, expected)


def test_wide_prefill_top512_contracts_and_negative_length_clamp():
    from hcu_adapter.kernels.indexer_prefill_wide_topk_triton import select_wide_prefill_topk

    device = 'cuda'
    logits = torch.zeros((4, 40960), dtype=torch.float32, device=device)
    starts = torch.zeros((4,), dtype=torch.int32, device=device)
    ends = torch.full((4,), 40960, dtype=torch.int32, device=device)
    out = torch.empty((4, 512), dtype=torch.int32, device=device)

    # Contract rejections (no fallback errors or partial writes)
    assert not select_wide_prefill_topk(logits[:0], starts[:0], ends[:0], out[:0])
    assert not select_wide_prefill_topk(logits[:1], starts[:1], ends[:1], out[:1])
    assert not select_wide_prefill_topk(logits[:, :32768], starts, ends, out)
    assert not select_wide_prefill_topk(logits, starts, torch.arange(8, device=device, dtype=torch.int32)[::2], out)
    if hasattr(torch, '_neg_view'):
        try:
            neg_view = torch._neg_view(ends)
        except RuntimeError:
            neg_view = None
        if neg_view is not None:
            assert not select_wide_prefill_topk(logits, starts, neg_view, out)

    # Numerically negative lengths (ends.neg(), is_neg() == False) clamp cleanly to 0 -> all -1
    neg_lengths = ends.neg()
    assert not neg_lengths.is_neg()
    assert select_wide_prefill_topk(logits, starts, neg_lengths, out, bounded=True)
    assert torch.equal(out, torch.full_like(out, -1))


@pytest.mark.parametrize('rows,width', [(2, 131072), (16, 131072)])
def test_wide_prefill_direct_top512_distant_ties(rows, width):
    from hcu_adapter.kernels.indexer_prefill_wide_topk_triton import select_wide_prefill_topk
    from hcu_adapter.kernels.indexer_topk_post_triton import finish_topk

    device = 'cuda'
    starts = torch.zeros((rows,), dtype=torch.int32, device=device)
    ends = torch.full((rows,), width - 17, dtype=torch.int32, device=device)
    scores = torch.full((rows, width), -5.0, dtype=torch.float32, device=device)
    # Row 0: >512 ties across distant columns
    scores[0, :150] = 3.0
    scores[0, 32600:33000] = 1.5
    scores[0, 65400:65800] = 1.5
    # Row 1: mixed signed zero below cutoff (-0.0 at lower cols) + negative NaN payload
    scores[1, 10:50] = -0.0
    scores[1, 50:120] = 0.0
    scores[1, 120:700] = -0.25
    scores[1, 32769] = float('inf')
    scores.view(torch.int32)[1, 32770] = -4194303  # 0xffc00001
    assert scores.view(torch.int32)[1, 32770] == -4194303
    if rows > 2:
        # The native zero bucket is full before it sees the late +0 values.
        scores[2, :600] = -0.0
        scores[2, width - 300:width - 40] = 0.0
        scores[2, 50000] = 3.0

    out = torch.empty((rows, 512), dtype=torch.int32, device=device)
    assert select_wide_prefill_topk(scores, starts, ends, out, bounded=True)
    cols = torch.arange(width, device=device)[None, :]
    ref_scores = scores.masked_fill(cols >= ends[:, None], -float('inf'))
    values, indices = ref_scores.topk(512, dim=1)
    expected = finish_topk(values, indices, starts, ends, 512, width)
    assert torch.equal(out, expected)


@pytest.mark.parametrize('rows,width', [(1, 4), (7, 32772), (128, 65536)])
def test_native_fp4_candidate_prefill(rows, width):
    from hcu_adapter.kernels.indexer_live_mask_triton import mask_decode_candidates
    from hcu_adapter.kernels.indexer_prefill_candidates_triton import write_prefill_candidate_blocks
    from hcu_adapter.kernels.indexer_topk_lightop import select_topk

    device = 'cuda'
    rng = torch.Generator(device=device).manual_seed(301)
    cols = torch.arange(width, device=device)
    # A permutation gives unique finite scores, including unique block maxima.
    scores = torch.randperm(width, device=device, generator=rng).float().repeat(rows, 1)
    ends = torch.randint(1, width + 1, (rows,), device=device, dtype=torch.int32, generator=rng)
    ends[-1] = width
    if rows > 1:
        ends[:3] = torch.tensor([0, 3, 513], device=device, dtype=torch.int32)
    starts = torch.zeros_like(ends)
    live = cols < ends[:, None]
    causal = scores.masked_fill(~live, -float('inf'))
    nblocks = (width + 7) // 8
    block_scores = torch.nn.functional.pad(causal, (0, nblocks * 8 - width),
                                           value=-float('inf')).reshape(rows, nblocks, 8).amax(2)
    block_ids = torch.arange(nblocks, device=device)
    newest = (ends[:, None] - 1) // 8
    block_scores.masked_fill_(block_ids == newest, float('inf'))
    top = block_scores.topk(min(nblocks, 2048), dim=1)
    expected = torch.full((rows, 2048), -1, device=device, dtype=torch.int32)
    expected[:, :top.indices.shape[1]] = top.indices.masked_fill(top.values == -float('inf'), -1)

    # Bounds must exclude uninitialized logits tails, including at the writer.
    scores.masked_fill_(~live, float('nan'))
    bank = torch.empty_like(expected)
    assert write_prefill_candidate_blocks(scores, ends, bank, 8)
    assert torch.equal(bank.sort(dim=1).values, expected.sort(dim=1).values)

    for reader in [False, True]:
        if reader:
            assert mask_decode_candidates(scores, ends, bank, 8)
            from dsv41_candidate_mask_oracle import apply_candidate_mask
            causal = apply_candidate_mask(causal, starts, ends, expected, 8)
        indices = select_topk(scores, starts, ends, 512, valid_lengths=ends)
        assert indices is not None
        top = causal.topk(min(width, 512), dim=1)
        target = torch.full_like(indices, -1)
        target[:, :top.indices.shape[1]] = top.indices.masked_fill(top.values == -float('inf'), -1)
        assert torch.equal(indices.sort(dim=1).values, target.sort(dim=1).values)
        short = ends <= 512
        assert torch.equal(indices[short].masked_fill(indices[short] < 0, width),
                           target[short].masked_fill(target[short] < 0, width).sort(dim=1).values)


def test_native_candidate_prefill_preserves_tied_cutoff_scores_and_newest_block():
    from hcu_adapter.kernels.indexer_live_mask_triton import mask_decode_candidates
    from hcu_adapter.kernels.indexer_prefill_candidates_triton import write_prefill_candidate_blocks
    from hcu_adapter.kernels.indexer_topk_lightop import select_topk

    width = 32772
    scores = torch.zeros((3, width), device='cuda')
    scores[0, :256] = 1.0
    scores[1, 1::2] = -0.0
    scores[2, 7] = float('nan')
    lengths = torch.tensor([32768, 23115, 19], dtype=torch.int32, device='cuda')
    bank = torch.empty((3, 2048), device='cuda', dtype=torch.int32)
    assert write_prefill_candidate_blocks(scores, lengths, bank, 8)
    for row in range(3):
        live = bank[row][bank[row] >= 0]
        assert live.numel() == min(2048, (lengths[row].item() + 7) // 8)
        assert live.unique().numel() == live.numel()
        assert torch.any(live == (lengths[row] - 1) // 8)
    assert (bank[0, :, None] == torch.arange(32, device='cuda')).any(dim=0).all()

    starts = torch.zeros_like(lengths)
    from dsv41_candidate_mask_oracle import apply_candidate_mask
    expected = apply_candidate_mask(scores, starts, lengths, bank, 8)
    reference = expected.topk(512, dim=1).values
    assert mask_decode_candidates(scores, lengths, bank, 8)
    positions = select_topk(scores, starts, lengths, 512, valid_lengths=lengths)
    assert positions is not None
    valid = positions >= 0
    assert torch.all(~valid | (positions < lengths[:, None]))
    actual = scores.gather(1, positions.long().clamp_min(0)).masked_fill_(~valid, -float('inf'))
    torch.testing.assert_close(actual.sort(dim=1).values,
                               reference.sort(dim=1).values, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize('page_size', [32, 64])
def test_gather_584_byte_kv_matches_encoded_rows(page_size):
    from hcu_adapter.kernels.dsv41_prefill_kv_gather_triton import try_gather_compressed_prefill

    # Keep the oracle independent of a serving framework. The tail contains
    # raw BF16 bits and each 64-element FP8 block has one UE8M0 scale.
    pages = 40
    pitch = ((page_size * 584 + 511) // 512) * 512
    gen = torch.Generator(device='cuda').manual_seed(23)
    raw = torch.randint(0, 120, (pages, pitch), dtype=torch.uint8, device='cuda', generator=gen)
    cache = raw.as_strided((pages, page_size, 584), (pitch, 584, 1))
    records = raw[:, :page_size * 576].reshape(pages, page_size, 576)
    scale_bytes = raw[:, page_size * 576:page_size * 584].reshape(pages, page_size, 8)
    scale_bytes.copy_(torch.randint(120, 133, scale_bytes.shape, dtype=torch.uint8,
                                    device='cuda', generator=gen))
    fp8 = records[:, :, :448].contiguous().view(torch.float8_e4m3fn).float()
    scales = torch.exp2(scale_bytes[:, :, :7].float() - 127)
    expected_head = (fp8.reshape(pages, page_size, 7, 64) * scales.unsqueeze(-1)).reshape(
        pages, page_size, 448).bfloat16()
    tail = records[:, :, 448:].contiguous().view(torch.bfloat16)
    expected = torch.cat((expected_head, tail), dim=-1)
    table = torch.randperm(pages, device='cuda', dtype=torch.int32, generator=gen).reshape(2, -1)
    lengths = torch.tensor([579, 513], device='cuda', dtype=torch.int32)
    out = torch.zeros((2, 584, 512), device='cuda', dtype=torch.bfloat16)
    assert try_gather_compressed_prefill(out, cache, lengths, table, page_size, 3, 579)
    assert not try_gather_compressed_prefill(out, cache, lengths, table[:1], page_size, 3, 579)
    assert not try_gather_compressed_prefill(out, cache, lengths, table[:, :1], page_size, 3, 579)
    strided = cache.as_strided(cache.shape, (pitch, 0, 1))
    assert not try_gather_compressed_prefill(out, strided, lengths, table, page_size, 3, 579)
    rows = expected[table.long()].reshape(2, -1, 512)
    for i, count in enumerate([579, 513]):
        assert torch.equal(out[i, 3:3 + count].view(torch.int16), rows[i, :count].view(torch.int16))
        assert torch.count_nonzero(out[i, :3]) == 0
        assert torch.count_nonzero(out[i, 3 + count:]) == 0


@pytest.mark.parametrize('rows', [257, 2049])
def test_grouped_int8_projection_preserves_per_row_scale_and_order(rows):
    from lightop.quant import per_token_quant_int8
    from hcu_adapter.kernels.dsv41_grouped_int8_triton import try_grouped_projection

    generator = torch.Generator(device='cuda').manual_seed(3407)
    x = torch.randn((rows, 8, 4096), device='cuda', generator=generator, dtype=torch.bfloat16)
    x[0].zero_()
    weight = torch.randint(-127, 128, (8192, 4096), device='cuda', generator=generator,
                           dtype=torch.int8)
    scales = torch.rand((8192, 1), device='cuda', generator=generator)
    codes, input_scales = per_token_quant_int8(x.flatten(0, 1))
    codes = codes.reshape(rows, 8, 4096)
    input_scales = input_scales.reshape(rows, 8, 1)
    out = try_grouped_projection(x, weight, scales)
    assert out is not None
    # Include the unaligned last row while keeping the reference GEMM aligned.
    selected = torch.arange(rows - 32, rows, device='cuda')
    selected[0] = 0
    for group in range(8):
        w = weight[group * 1024:(group + 1) * 1024]
        ws = scales[group * 1024:(group + 1) * 1024].T
        accum = torch._int_mm(codes[selected, group].contiguous(), w.T)
        expected = (accum.float() * input_scales[selected, group] * ws).bfloat16()
        assert torch.equal(out[selected, group], expected)


@pytest.mark.parametrize("rows", [0, 1, 33, 513])
def test_grouped_wo_a_matches_integer_reference(rows):
    from hcu_adapter.kernels.dsv41_grouped_int8_triton import grouped_projection

    generator = torch.Generator(device="cuda").manual_seed(77)
    groups, rank, width = 8, 1024, 4096
    x = torch.randn(rows, groups, width, device="cuda", dtype=torch.bfloat16, generator=generator)
    # Exact power-of-two scales keep values at half-integer ties independent
    # of the GPU reciprocal approximation used by the activation quantizer.
    x[:, :, 0] = 127
    x *= (2.0 ** torch.arange(groups, device="cuda")).view(1, groups, 1)
    x[:, 0].zero_()
    weights = torch.randint(-127, 128, (groups * rank, width), device="cuda",
                            dtype=torch.int8, generator=generator)
    scales = torch.rand(groups * rank, 1, device="cuda", generator=generator) * 0.02
    actual = grouped_projection(x, weights, scales)
    assert actual.shape == (rows, groups, rank)
    assert actual.dtype == torch.bfloat16
    if rows:
        cols = [0, rank // 2, rank - 1]
        peak = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-10)
        codes = (x.float() * (127 / peak)).round().to(torch.int32)
        w = weights.view(groups, rank, width)[:, cols].int()
        accum = (codes.unsqueeze(2) * w).sum(-1, dtype=torch.int32)
        expected = accum.float() * (peak / 127) * scales.view(groups, rank)[:, cols]
        torch.testing.assert_close(actual[:, :, cols], expected.bfloat16(), rtol=0, atol=0)
