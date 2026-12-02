"""Independent next-token draws and their response metadata."""

from __future__ import annotations

import msgspec
import numpy as np
import pybase64
import torch

TOKEN_IDS_KEY = "sampling_distribution_token_ids"
LOG_PROBS_KEY = "sampling_distribution_log_probs"
DISTRIBUTION_SAMPLE_KEYS = (TOKEN_IDS_KEY, LOG_PROBS_KEY)


def sample_distribution(
    weights: torch.Tensor,
    count: int,
    *,
    seed: int,
    token_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=weights.device).manual_seed(seed)
    indices = torch.multinomial(weights, count, replacement=True, generator=generator)
    ids = indices if token_ids is None else token_ids.gather(-1, indices)
    log_probs = (weights.gather(-1, indices) / weights.sum(-1, keepdim=True)).log()
    return ids.to(torch.int32), log_probs


class DistributionSamplesOutput(msgspec.Struct, frozen=True):
    rows: tuple[int, ...]
    # One [positions, K] tensor per request; ordinary decoding has one position.
    token_ids: tuple[torch.Tensor, ...]
    log_probs: tuple[torch.Tensor, ...]

    @classmethod
    def from_probs(
        cls,
        *,
        weights: torch.Tensor,
        counts: list[int],
        seeds: list[int],
        positions: torch.Tensor,
        token_ids: torch.Tensor | None = None,
        batch_rows: torch.Tensor | None = None,
        num_positions: torch.Tensor | None = None,
    ) -> DistributionSamplesOutput:
        rows, ids, log_probs = [], [], []
        positions = positions.tolist()
        lengths = None if num_positions is None else num_positions.tolist()
        source_rows = range(len(counts)) if batch_rows is None else batch_rows.tolist()
        for source, row in enumerate(source_rows):
            length = weights.shape[1] if lengths is None else lengths[row]
            if not counts[row] or not length:
                continue
            seed = (seeds[row] + positions[row] * 0x9E3779B1) % (1 << 63)
            row_ids, row_log_probs = sample_distribution(
                weights[source, :length],
                counts[row],
                seed=seed,
                token_ids=None if token_ids is None else token_ids[source, :length],
            )
            rows.append(row)
            ids.append(row_ids)
            log_probs.append(row_log_probs)
        return cls(tuple(rows), tuple(ids), tuple(log_probs))

    def copy_to_host(self, copy_tensor) -> DistributionSamplesOutput:
        return DistributionSamplesOutput(
            self.rows,
            tuple(copy_tensor(ids) for ids in self.token_ids),
            tuple(copy_tensor(values) for values in self.log_probs),
        )

    def consume(self, batch, commits) -> None:
        for row, ids, log_probs in zip(
            self.rows, self.token_ids, self.log_probs, strict=True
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
                target = req.customized_info.setdefault(key, [])
                if len(target) != commit.output_index:
                    raise RuntimeError(
                        "Sampling distribution draws lost response-token alignment"
                    )
                target.extend(values[:num_accept_tokens].numpy().copy())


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
