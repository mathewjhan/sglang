"""Independent sampling and committed response metadata, without a model."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import numpy as np
import pybase64
import torch

from sglang.srt.managers.auxiliary_output import CommittedTokens
from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
from sglang.srt.sampling.distribution_samples import (
    DISTRIBUTION_SAMPLE_KEYS,
    DistributionSamplesOutput,
    encode_distribution_samples,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestDistributionSamples(CustomTestCase):
    def test_committed_rows_and_binary_response(self):
        count = 3
        ids = torch.tensor([[17, 17, 9]], dtype=torch.int32)
        log_probs = torch.tensor([[0.6, 0.6, 0.4]]).log()
        output = DistributionSamplesOutput(
            (0, 1), torch.stack([ids, ids]), torch.stack([log_probs, log_probs])
        )
        reqs = [
            SimpleNamespace(customized_info=None),
            SimpleNamespace(customized_info=None),
        ]
        copy_tensor = Mock(side_effect=torch.clone)
        output.copy_to_host(copy_tensor).consume(
            SimpleNamespace(reqs=reqs), [CommittedTokens(0, (3,)), None]
        )
        self.assertEqual(copy_tensor.call_count, 2)
        self.assertIsNone(reqs[1].customized_info)
        encoded = encode_distribution_samples(count, reqs[0].customized_info)
        self.assertEqual(encoded["shape"], [1, 3])
        np.testing.assert_array_equal(
            np.frombuffer(pybase64.b64decode(encoded["token_ids_b64"]), dtype="<i4"),
            ids.numpy().ravel(),
        )
        np.testing.assert_allclose(
            np.frombuffer(pybase64.b64decode(encoded["log_probs_b64"]), dtype="<f4"),
            log_probs.numpy().ravel(),
        )
        self.assertEqual(set(reqs[0].customized_info), set(DISTRIBUTION_SAMPLE_KEYS))
        empty = encode_distribution_samples(3, {})
        self.assertEqual(empty["shape"], [0, 3])
        self.assertEqual(empty["log_probs_b64"], "")

    def test_request_count_and_defaulted_ipc_fields(self):
        tokenized = TokenizedGenerateReqInput(
            input_text=None,
            input_ids=None,
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            sampling_distribution_samples=3,
            sampling_distribution_seed=17,
        )
        wire = msgspec.msgpack.encode(tokenized)
        restored = msgspec.msgpack.decode(wire, type=TokenizedGenerateReqInput)
        self.assertEqual(
            (
                restored.sampling_distribution_samples,
                restored.sampling_distribution_seed,
            ),
            (3, 17),
        )
        old_wire = msgspec.msgpack.encode(msgspec.msgpack.decode(wire)[:-2])
        restored = msgspec.msgpack.decode(old_wire, type=TokenizedGenerateReqInput)
        self.assertEqual(
            (
                restored.sampling_distribution_samples,
                restored.sampling_distribution_seed,
            ),
            (0, 0),
        )


if __name__ == "__main__":
    unittest.main()
