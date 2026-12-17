"""Independent next-token draws and their response metadata."""

from __future__ import annotations

import msgspec
import numpy as np
import pybase64
import torch

TOKEN_IDS_KEY = "sampling_distribution_token_ids"
LOG_PROBS_KEY = "sampling_distribution_log_probs"
DISTRIBUTION_SAMPLE_KEYS = (TOKEN_IDS_KEY, LOG_PROBS_KEY)


class DistributionSamplesOutput(msgspec.Struct, frozen=True):
    rows: tuple[int, ...]
    # Both tensors are [requests, committed positions, K].
    token_ids: torch.Tensor
    log_probs: torch.Tensor

    def copy_to_host(self, copy_tensor) -> DistributionSamplesOutput:
        return DistributionSamplesOutput(
            self.rows, copy_tensor(self.token_ids), copy_tensor(self.log_probs)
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
