"""Draw a response token and independent Monte Carlo samples from the same row."""

import torch
import triton
import triton.language as tl


@triton.jit
def _block_sums(weights, sums, N: tl.constexpr, BLOCKS: tl.constexpr, W: tl.constexpr):
    row = tl.program_id(1)
    block = tl.program_id(0) * 8 + tl.arange(0, 8)
    index = block[:, None] * W + tl.arange(0, W)[None, :]
    w = tl.load(weights + row * N + index, index < N, 0).to(tl.float64)
    tl.store(sums + row * BLOCKS + block, tl.sum(w, 1), block < BLOCKS)


@triton.jit
def _prefix_sums(sums, BLOCKS: tl.constexpr, SIZE: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, SIZE)
    ptr = sums + row * BLOCKS + i
    tl.store(ptr, tl.cumsum(tl.load(ptr, i < BLOCKS, 0), 0), i < BLOCKS)


@triton.jit
def _draw(
    weights,
    prefixes,
    uniforms,
    token_ids,
    responses,
    ids,
    logprobs,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCKS: tl.constexpr,
    W: tl.constexpr,
    DRAWS: tl.constexpr,
    REMAP: tl.constexpr,
):
    row = tl.program_id(1)
    draw = tl.program_id(0) * DRAWS + tl.arange(0, DRAWS)
    u = tl.load(uniforms + row * (K + 1) + draw, draw <= K, 0)
    slot = tl.arange(0, W)
    if BLOCKS == 1:
        w = tl.load(weights + row * N + slot, slot < N, 0).to(tl.float64)
        prefix = tl.cumsum(w, 0)
        mass = tl.max(prefix, 0)
        target = u * mass
        col = tl.min(
            tl.where(
                (w[None, :] > 0) & (prefix[None, :] > target[:, None]), slot[None, :], N
            ),
            1,
        )
        last = tl.max(tl.where(w > 0, slot, -1), 0)
    else:
        p = prefixes + row * BLOCKS
        mass = tl.load(p + BLOCKS - 1)
        target = u * mass
        # Keep the target strictly below the total, even if the multiplication rounds up.
        target = tl.minimum(
            target, (mass.to(tl.int64, bitcast=True) - 1).to(tl.float64, bitcast=True)
        )
        block = tl.full((DRAWS,), -1, tl.int32)
        for j in tl.static_range(BLOCKS.bit_length()):
            trial = block + (1 << (BLOCKS.bit_length() - 1 - j))
            prefix = tl.load(p + trial, trial < BLOCKS - 1, float("inf"))
            block = tl.where(prefix <= target, trial, block)
        block += 1
        before = tl.load(p + block - 1, block > 0, 0)
        index = block[:, None] * W + slot[None, :]
        w = tl.load(weights + row * N + index, index < N, 0).to(tl.float64)
        prefix = tl.cumsum(w, 1)
        col = tl.min(
            tl.where((w > 0) & (prefix > (target - before)[:, None]), index, N), 1
        )
        last = tl.max(tl.where(w > 0, index, -1), 1)
    col = tl.where(col == N, last, col)
    tl.device_assert(col >= 0, "The sampling distribution must have positive mass")
    value = tl.load(weights + row * N + col, col >= 0, float("nan"))
    token = tl.load(token_ids + row * N + col, col >= 0, -1) if REMAP else col
    tl.store(responses + row + draw, token, draw == 0)
    extra = (draw > 0) & (draw <= K)
    offset = row * K + draw - 1
    tl.store(ids + offset, token, extra)
    tl.store(logprobs + offset, tl.log(value.to(tl.float64) / mass), extra)


def sample_response_and_mc(weights, count, token_ids=None):
    """Return [batch] response IDs and [batch, count] MC token IDs and logprobs."""
    weights = weights.contiguous()
    batch, vocab = weights.shape
    uniforms = torch.rand(
        (batch, count + 1), device=weights.device, dtype=torch.float64
    )
    responses = torch.empty((batch,), dtype=torch.int32, device=weights.device)
    ids = torch.empty((batch, count), dtype=torch.int32, device=weights.device)
    logprobs = weights.new_empty((batch, count))
    width = min(256, triton.next_power_of_2(vocab))
    blocks = triton.cdiv(vocab, width)
    prefixes = None
    if blocks > 1:
        prefixes = torch.empty(
            (batch, blocks), dtype=torch.float64, device=weights.device
        )
        _block_sums[(triton.cdiv(blocks, 8), batch)](
            weights, prefixes, vocab, blocks, width
        )
        _prefix_sums[(batch,)](prefixes, blocks, triton.next_power_of_2(blocks))
    if token_ids is not None:
        token_ids = token_ids.contiguous()
    _draw[(triton.cdiv(count + 1, 4), batch)](
        weights,
        prefixes,
        uniforms,
        token_ids,
        responses,
        ids,
        logprobs,
        vocab,
        count,
        blocks,
        width,
        4,
        token_ids is not None,
    )
    return responses, ids, logprobs
