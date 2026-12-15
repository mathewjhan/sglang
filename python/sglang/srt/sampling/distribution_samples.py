"""Independent next-token draws and their response metadata."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

import msgspec
import numpy as np
import pybase64
import torch

from sglang.srt.layers.sampling_renorm import (
    joint_top_k_top_p_weights,
    min_p_weights,
    top_k_renorm_prob,
    top_p_renorm_prob,
    torch_filtered_weights,
)
from sglang.srt.managers.auxiliary_output import (
    CompositeDeviceAuxiliaryOutput,
    DeviceAuxiliaryOutput,
    append_auxiliary_output,
)
from sglang.srt.sampling.sampling_mask import _GrowableArray
from sglang.srt.utils import is_cuda

if TYPE_CHECKING:
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

TOKEN_IDS_KEY = "sampling_distribution_token_ids"
LOG_PROBS_KEY = "sampling_distribution_log_probs"
DISTRIBUTION_SAMPLE_KEYS = (TOKEN_IDS_KEY, LOG_PROBS_KEY)


def distribution_weights(probs, info, backend):
    if info.sampling_seed is not None or backend == "pytorch":
        # Keep the full sort when tie order is observable through a seed or support replay.
        full_sort = (
            info.sampling_seed is not None
            or any(info.sampling_distribution_seeded or [])
            or info.sampling_mask_batch_indices is not None
        )
        weights, ids = torch_filtered_weights(
            probs,
            info.top_ks,
            info.top_ps,
            info.min_ps if info.need_min_p_sampling else None,
            max_top_k=None if full_sort else info.max_top_k,
        )
        return weights, ids.to(torch.int32)
    if backend in ("flashinfer", "intel_xpu"):
        if info.need_min_p_sampling:
            probs = top_p_renorm_prob(probs, info.top_ps)
            probs = top_k_renorm_prob(probs, info.top_ks)
            return min_p_weights(probs, info.min_ps), None
        return joint_top_k_top_p_weights(
            probs,
            info.top_ks if info.need_top_k_sampling else None,
            info.top_ps if info.need_top_p_sampling else None,
        ), None
    raise ValueError(f"Unsupported distribution sampling backend: {backend}")


def sample_distribution(
    weights: torch.Tensor,
    count: int,
    *,
    seeds: list[int] | torch.Tensor | None,
    positions: torch.Tensor,
    token_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample K columns for each [request, position] distribution."""
    batch, length, vocab = weights.shape
    if vocab == 1:
        shape = (batch, length, count)
        ids = torch.zeros(shape, device=weights.device, dtype=torch.int32)
        if token_ids is not None:
            ids.copy_(token_ids)
        return ids, weights.new_zeros(shape)

    device = weights.device
    if seeds is None:
        indices = torch.multinomial(weights.reshape(-1, vocab), count, replacement=True)
        indices = indices.view(batch, length, count)
        mass = weights.sum(-1, keepdim=True)
    elif device.type == "cuda":
        from sglang.kernels.ops.sampling.murmur_hash import murmur_hash32

        row_seeds = torch.as_tensor(seeds, dtype=torch.int64).to(
            device, non_blocking=True
        )
        if length > 1:
            row_seeds = row_seeds.repeat_interleave(length)
            positions = positions[:, None] + torch.arange(length, device=device)
        hashes = murmur_hash32(
            row_seeds.to(torch.uint64),
            positions.reshape(-1).to(torch.uint64).contiguous(),
            torch.arange(count, device=device),
        )
        # Midpoints keep each draw strictly inside (0, mass), even at either hash endpoint.
        uniforms = (hashes.to(torch.float64) + 0.5) * (2.0**-32)
        cdf = weights.cumsum(-1, dtype=torch.float64)
        mass = cdf[..., -1:]
        indices = torch.searchsorted(
            cdf, uniforms.view(batch, length, count) * mass, right=True
        )
    else:
        indices = []
        generator = torch.Generator(device=device)
        if isinstance(seeds, torch.Tensor):
            seeds = seeds.tolist()
        for row, (seed, pos) in enumerate(zip(seeds, positions.tolist(), strict=True)):
            generator.manual_seed((seed + pos * 0x9E3779B1) % (1 << 63))
            indices.append(
                torch.multinomial(
                    weights[row], count, replacement=True, generator=generator
                )
            )
        indices = torch.stack(indices)
        mass = weights.sum(-1, keepdim=True)
    ids = indices if token_ids is None else token_ids.gather(-1, indices)
    log_probs = (weights.gather(-1, indices) / mass).log().to(weights.dtype)
    return ids.to(torch.int32), log_probs


def sample_response_and_distribution(
    probs: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    positions: torch.Tensor,
    *,
    responses: torch.Tensor | None,
    token_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, DeviceAuxiliaryOutput]:
    """Draw K+1 for MC rows, preserving any native responses supplied for K=0."""
    counts = sampling_info.sampling_distribution_samples
    explicit_seeds = sampling_info.sampling_distribution_seeded or [False] * len(counts)
    groups = defaultdict(list)
    for row, (count, seeded) in enumerate(zip(counts, explicit_seeds, strict=True)):
        if count:
            groups[count, seeded].append(row)
        elif responses is None:
            raise ValueError("K=0 rows require native response IDs")

    output = None
    for (count, seeded), rows in groups.items():
        index = slice(None) if len(rows) == len(counts) else rows
        weights = probs[index]
        group_ids = token_ids[index] if token_ids is not None else None
        seeds = sampling_info.sampling_seed
        if seeds is not None:
            seeds = seeds[index]
        if not seeded and seeds is None and is_cuda() and weights.is_cuda:
            from sglang.kernels.ops.sampling.distribution import (
                sample_response_and_mc,
            )

            response, ids, log_probs = sample_response_and_mc(weights, count, group_ids)
            ids, log_probs = ids[:, None], log_probs[:, None]
        else:
            if seeded and seeds is None:
                seeds = [sampling_info.sampling_distribution_seeds[row] for row in rows]
            ids, log_probs = sample_distribution(
                weights[:, None],
                count + 1,
                seeds=seeds,
                positions=positions[index],
                token_ids=group_ids[:, None] if group_ids is not None else None,
            )
            response = ids[:, 0, 0].contiguous()
            ids, log_probs = (
                ids[:, :, 1:].contiguous(),
                log_probs[:, :, 1:].contiguous(),
            )
        output = append_auxiliary_output(
            output, DistributionSamplesOutput(tuple(rows), ids, log_probs)
        )
        if len(rows) == len(counts):
            return response, output
        if responses is None:
            responses = response.new_empty(len(counts))
        responses[rows] = response
    return responses, output


class DistributionSamplesOutput(msgspec.Struct, frozen=True):
    rows: tuple[int, ...]
    # Both tensors are [requests, committed positions, K].
    token_ids: torch.Tensor
    log_probs: torch.Tensor

    @classmethod
    def from_probs(
        cls,
        *,
        weights: torch.Tensor,
        counts: list[int],
        seeds: list[int],
        positions: torch.Tensor,
        token_ids: torch.Tensor | None = None,
        num_positions: torch.Tensor | None = None,
    ) -> DeviceAuxiliaryOutput:
        lengths = None if num_positions is None else num_positions.tolist()
        groups = defaultdict(list)
        for row, count in enumerate(counts):
            length = weights.shape[1] if lengths is None else lengths[row]
            if count and length:
                groups[count, length].append(row)

        outputs = []
        for (count, length), rows in groups.items():
            index = slice(None) if len(rows) == len(counts) else rows
            ids, log_probs = sample_distribution(
                weights[index, :length],
                count,
                seeds=[seeds[row] for row in rows],
                positions=positions[index],
                token_ids=None if token_ids is None else token_ids[index, :length],
            )
            outputs.append(cls(tuple(rows), ids, log_probs))
        if len(outputs) == 1:
            return outputs[0]
        return CompositeDeviceAuxiliaryOutput(tuple(outputs))

    def copy_to_host(self, copy_tensor) -> DistributionSamplesOutput:
        return DistributionSamplesOutput(
            self.rows, copy_tensor(self.token_ids), copy_tensor(self.log_probs)
        )

    def consume(self, batch, commits) -> None:
        for row, ids, log_probs in zip(
            self.rows, self.token_ids.numpy(), self.log_probs.numpy(), strict=True
        ):
            commit = commits[row]
            if commit is None:
                continue
            num_accept_tokens = len(commit.token_ids)
            if num_accept_tokens > ids.shape[0]:
                raise RuntimeError(
                    "Sampling distribution draws do not cover the committed tokens"
                )
            req = batch.reqs[row]
            if req.customized_info is None:
                req.customized_info = {}
            for key, values in ((TOKEN_IDS_KEY, ids), (LOG_PROBS_KEY, log_probs)):
                target = req.customized_info.get(key)
                if (len(target) if target is not None else 0) != commit.output_index:
                    raise RuntimeError(
                        "Sampling distribution draws lost response-token alignment"
                    )
                accepted = values[:num_accept_tokens]
                if target is None:
                    req.customized_info[key] = _GrowableArray(
                        accepted.copy(), len(accepted)
                    )
                else:
                    target.extend(accepted)


def encode_distribution_samples(count: int, accumulated: dict) -> dict:
    result = {}
    for key, name, dtype in (
        (TOKEN_IDS_KEY, "token_ids", "<i4"),
        (LOG_PROBS_KEY, "log_probs", "<f4"),
    ):
        values = np.asarray(accumulated.get(key, []), dtype=dtype).reshape(-1, count)
        if "shape" in result and result["shape"] != list(values.shape):
            raise RuntimeError(
                "Sampling distribution token IDs and log probabilities must have matching shapes"
            )
        result["shape"] = list(values.shape)
        result[f"{name}_dtype"] = values.dtype.name
        result[f"{name}_b64"] = pybase64.b64encode(values.tobytes()).decode("ascii")
    return result
