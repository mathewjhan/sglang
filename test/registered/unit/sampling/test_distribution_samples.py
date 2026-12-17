"""Independent sampling and committed response metadata, without a model."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import numpy as np
import pybase64
import torch

from sglang.srt.managers.auxiliary_output import CommittedTokens
from sglang.srt.managers.io_struct import GenerateReqInput, TokenizedGenerateReqInput
from sglang.srt.sampling.distribution_samples import (
    DISTRIBUTION_SAMPLE_KEYS,
    DistributionSamplesOutput,
    encode_distribution_samples,
    sample_distribution,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestDistributionSamples(CustomTestCase):
    def test_sampler_returns_draws_from_the_generation_distribution(self):
        from sglang.srt.layers import sampler as sampler_module
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

        sampler = sampler_module.Sampler.__new__(sampler_module.Sampler)
        torch.nn.Module.__init__(sampler)
        sampler.use_log_softmax_logprob = False
        sampler.enable_deterministic = True
        sampler.use_ascend_backend = False
        sampler.tp_sync_group = None
        sampler.sampling_mask_max_tokens = 4
        logits = torch.tensor(
            [[1.0, 0.0, 2.0, -1.0], [0.0, -1.0, 2.0, 1.0], [0.0, 2.0, 1.0, -1.0]]
        )
        for top_k, top_p, min_p, collect_support, seeded in (
            (4, 1.0, 0.0, False, False),
            (2, 1.0, 0.0, False, False),
            (2, 1.0, 0.0, True, False),
            (4, 0.8, 0.0, False, False),
            (4, 1.0, 0.5, False, False),
            (1, 1.0, 0.0, True, False),
            (2, 1.0, 0.0, True, True),
        ):
            info = SamplingBatchInfo(
                temperatures=torch.full((3, 1), 0.7),
                top_ps=torch.full((3,), top_p),
                top_ks=torch.full((3,), top_k, dtype=torch.int32),
                min_ps=torch.full((3,), min_p),
                is_all_greedy=top_k == 1,
                is_any_greedy=top_k == 1,
                need_top_p_sampling=top_p < 1,
                need_top_k_sampling=top_k < 4,
                need_min_p_sampling=min_p > 0,
                vocab_size=4,
                device="cpu",
                max_top_k=top_k,
                sampling_seed=torch.tensor([11, 13, 17]) if seeded else None,
                sampling_mask_batch_indices=torch.tensor([0])
                if collect_support
                else None,
                return_sampling_masks=[collect_support, False, False],
            )
            with (
                self.subTest(
                    top_k=top_k,
                    top_p=top_p,
                    min_p=min_p,
                    collect_support=collect_support,
                    seeded=seeded,
                ),
                patch.object(
                    sampler_module,
                    "get_exec",
                    return_value=SimpleNamespace(
                        kernel=SimpleNamespace(sampling_backend="pytorch")
                    ),
                ),
            ):
                info.sampling_distribution_samples = [2000] * 3
                info.sampling_distribution_seeds = [113, 321, 731]
                output = LogitsProcessorOutput(next_token_logits=logits.clone())
                torch.manual_seed(19)
                tokens = sampler(output, info, False, [], [], torch.tensor([2, 2, 2]))

                probs = (logits / 0.7).softmax(-1)
                if top_k == 1 or min_p > 0:
                    probs[logits != 2] = 0
                elif top_k == 2 or top_p < 1:
                    probs[logits < 1] = 0
                probs /= probs.sum(-1, keepdim=True)
                selected = probs.gather(1, tokens.long()[:, None])
                self.assertTrue((selected > 0).all())
                if collect_support:
                    torch.testing.assert_close(
                        output.sampling_mask_output.selected_logprobs, selected[0].log()
                    )
                draws = output.auxiliary_device_output
                self.assertEqual(draws.rows, (0, 1, 2))
                ids = draws.token_ids[:, 0].long()
                expected_logs = probs.gather(1, ids).log()
                self.assertTrue(torch.isfinite(expected_logs).all())
                torch.testing.assert_close(draws.log_probs[:, 0], expected_logs)
                counts = torch.stack([row.bincount(minlength=4) for row in ids]) / 2000
                torch.testing.assert_close(counts, probs, atol=0.035, rtol=0)
                if not seeded and top_k != 1:
                    # Match a single draw of K+1 even when the backend sorts the vocabulary.
                    if (
                        info.need_top_k_sampling
                        or info.need_top_p_sampling
                        or info.need_min_p_sampling
                    ):
                        weights, permutation = probs.sort(dim=-1, descending=True)
                        if info.need_top_k_sampling and not collect_support:
                            weights, permutation = (
                                weights[:, :top_k],
                                permutation[:, :top_k],
                            )
                    else:
                        weights, permutation = probs, None
                    torch.manual_seed(19)
                    expected = torch.multinomial(weights, 2001, replacement=True)
                    if permutation is not None:
                        expected = permutation.gather(1, expected)
                    actual = torch.cat((tokens.long()[:, None], ids), dim=1)
                    torch.testing.assert_close(actual, expected)

    def test_joint_draws_reproduce_a_seeded_request_in_a_mixed_batch(self):
        from sglang.srt.layers import sampler as sampler_module
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

        device = "cuda" if torch.cuda.is_available() else "cpu"
        probs = torch.tensor([[0.2, 0.0, 0.8]], device=device)

        sampler = sampler_module.Sampler.__new__(sampler_module.Sampler)
        torch.nn.Module.__init__(sampler)
        sampler.use_log_softmax_logprob = False
        sampler.use_ascend_backend = False
        sampler.enable_deterministic = True
        sampler.tp_sync_group = None
        sampler.sampling_mask_max_tokens = 2
        backend = SimpleNamespace(kernel=SimpleNamespace(sampling_backend="pytorch"))

        def run(counts, seeds, positions):
            size = len(counts)
            mask_row = size // 2
            info = SamplingBatchInfo(
                temperatures=torch.ones(size, 1, device=device),
                top_ks=torch.full((size,), 2, device=device),
                top_ps=torch.ones(size, device=device),
                min_ps=torch.zeros(size, device=device),
                is_all_greedy=False,
                is_any_greedy=False,
                need_top_k_sampling=True,
                need_top_p_sampling=False,
                need_min_p_sampling=False,
                vocab_size=3,
                max_top_k=2,
                sampling_mask_batch_indices=torch.tensor([mask_row], device=device),
                sampling_distribution_samples=counts,
                sampling_distribution_seeded=[seed is not None for seed in seeds],
                sampling_distribution_seeds=seeds,
            )
            output = LogitsProcessorOutput(
                next_token_logits=probs.log().repeat(size, 1)
            )
            torch.manual_seed(19)
            with patch.object(sampler_module, "get_exec", return_value=backend):
                tokens = sampler(
                    output, info, False, [], [], torch.tensor(positions, device=device)
                )
            mask = output.sampling_mask_output
            torch.testing.assert_close(
                mask.selected_logprobs, probs[0, tokens[mask_row].long()].log().view(1)
            )
            self.assertEqual(mask.lengths.tolist(), [2])
            reqs = [SimpleNamespace(customized_info=None) for _ in counts]
            if output.auxiliary_device_output is not None:
                output.auxiliary_device_output.copy_to_host(lambda t: t.cpu()).consume(
                    SimpleNamespace(reqs=reqs),
                    [CommittedTokens(0, (int(token),)) for token in tokens],
                )
            return tokens, [r.customized_info for r in reqs]

        alone, expected = run([64], [73], [11])
        with patch.object(
            sampler, "_sample_from_probs", wraps=sampler._sample_from_probs
        ) as native_draw:
            mixed, results = run([4, 0, 64], [None, None, 73], [5, 7, 11])
            native_draw.assert_called_once()
        native, _ = run([0, 0, 0], [None, None, None], [5, 7, 11])
        torch.testing.assert_close(native[1], mixed[1])
        torch.testing.assert_close(alone[0], mixed[2])
        self.assertIsNone(results[1])
        self.assertEqual(results[0][DISTRIBUTION_SAMPLE_KEYS[0]][0].shape, (4,))
        for key in DISTRIBUTION_SAMPLE_KEYS:
            np.testing.assert_array_equal(results[2][key], expected[0][key])

    def test_replacement_probabilities_and_independent_randomness(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        get_rng_state = (
            torch.cuda.get_rng_state if device == "cuda" else torch.get_rng_state
        )
        weights = torch.tensor([[[2.0, 1.0, 0.0]]], device=device)
        positions = torch.tensor([0], device=device)
        state = get_rng_state().clone()
        ids, log_probs = sample_distribution(
            weights,
            20000,
            seeds=[7],
            positions=positions,
            token_ids=torch.tensor([[[17, 9, 4]]], device=device),
        )
        torch.testing.assert_close(get_rng_state(), state)
        self.assertEqual(set(ids.flatten().tolist()), {17, 9})
        self.assertAlmostEqual((ids == 17).float().mean().item(), 2 / 3, delta=0.01)
        expected = torch.where(ids == 17, 2 / 3, 1 / 3).log()
        torch.testing.assert_close(log_probs, expected)
        other_ids, absent = sample_distribution(
            weights, 1, seeds=[7], positions=positions
        )
        self.assertEqual(other_ids.shape, (1, 1, 1))
        torch.testing.assert_close(
            absent, (weights / weights.sum()).log().gather(-1, other_ids.long())
        )

    def test_draws_follow_request_across_batch_reordering_and_mixed_counts(self):
        counts = [64, 0, 16, 64]
        seeds = [11, 13, 17, 19]

        def sample(order, device):
            weights = torch.tensor([[[0.0, 0.3, 0.7, 0.0]]], device=device)
            positions = torch.tensor([7, 9, 11, 13], device=device)
            outputs = DistributionSamplesOutput.from_probs(
                weights=weights.expand(len(order), -1, -1),
                counts=[counts[i] for i in order],
                seeds=[seeds[i] for i in order],
                positions=positions[order],
            )
            reqs = [SimpleNamespace(customized_info=None) for _ in order]
            outputs.copy_to_host(lambda tensor: tensor.cpu()).consume(
                SimpleNamespace(reqs=reqs), [CommittedTokens(0, (1,))] * len(reqs)
            )
            return {i: req.customized_info for i, req in zip(order, reqs, strict=True)}

        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                full = sample([0, 1, 2, 3], device)
                self.assertIsNone(full[1])
                for i, values in sample([3, 2, 0], device).items():
                    ids = values[DISTRIBUTION_SAMPLE_KEYS[0]][0]
                    self.assertEqual(ids.shape, (counts[i],))
                    self.assertEqual(set(ids.tolist()), {1, 2})
                    for key in DISTRIBUTION_SAMPLE_KEYS:
                        np.testing.assert_array_equal(values[key], full[i][key])
                self.assertFalse(
                    np.array_equal(
                        full[0][DISTRIBUTION_SAMPLE_KEYS[0]],
                        full[3][DISTRIBUTION_SAMPLE_KEYS[0]],
                    )
                )

    def test_committed_rows_and_binary_response(self):
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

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
        manager = TokenizerManager.__new__(TokenizerManager)
        metadata = {
            key: [values, [None]] for key, values in reqs[0].customized_info.items()
        }
        for requested_count in (0, 3):
            state = SimpleNamespace(
                obj=GenerateReqInput(
                    input_ids=[1], sampling_distribution_samples=requested_count
                ),
                customized_info_accumulated={},
                customized_info_reported_keys=set(),
            )
            visible = {}
            manager.update_request_meta_info(
                visible, state, metadata, 0 if requested_count else 1, None
            )
            self.assertEqual(visible, {})
            if requested_count:
                self.assertEqual(
                    encode_distribution_samples(3, state.customized_info_accumulated),
                    encoded,
                )
            else:
                self.assertEqual(state.customized_info_accumulated, {})
        empty = encode_distribution_samples(3, {})
        self.assertEqual(empty["shape"], [0, 3])
        self.assertEqual(empty["log_probs_b64"], "")

    def test_request_count_and_defaulted_ipc_fields(self):
        request = GenerateReqInput(
            input_ids=[[1, 2], [3, 4]], sampling_distribution_samples=3
        )
        request.normalize_batch_and_arguments()
        self.assertEqual(request[1].sampling_distribution_samples, 3)
        with self.assertRaisesRegex(ValueError, "stream=False"):
            GenerateReqInput(
                input_ids=[1], stream=True, sampling_distribution_samples=3
            ).normalize_batch_and_arguments()
        for invalid in (-1, True, 1.5, {"count": 3}):
            with (
                self.subTest(count=invalid),
                self.assertRaisesRegex(ValueError, "nonnegative integer"),
            ):
                GenerateReqInput(
                    input_ids=[1], sampling_distribution_samples=invalid
                ).normalize_batch_and_arguments()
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

    def test_speculative_rows_keep_only_emitted_positions(self):
        from sglang.srt.speculative.spec_sampling_mask import (
            SpeculativeSamplingMaskCapture,
            collect_spec_distribution_samples,
        )

        probs = torch.tensor(
            [
                [[0.6, 0.4, 0], [0, 0.25, 0.75], [0.0, 0.0, 0.0]],
                [[0.1, 0.9, 0], [0.5, 0.5, 0], [0, 0.3, 0.7]],
            ]
        )
        logits = probs.log().reshape(-1, 3)
        info = SimpleNamespace(
            is_all_greedy=False,
            temperatures=torch.ones(2, 1),
            need_top_k_sampling=True,
            need_top_p_sampling=False,
            top_ks=torch.tensor([2, 2]),
            top_ps=torch.ones(2),
            sampling_distribution_samples=[64, 64],
            sampling_distribution_seeds=[17, 31],
            sampling_mask_batch_indices=torch.tensor([0]),
            sampling_mask_top_ks=[2, 1],
            sampling_support_logprobs_capture_indices=torch.tensor([0]),
        )
        draft = SimpleNamespace(max_top_k=2, uniform_top_k_value=2)
        capture = SpeculativeSamplingMaskCapture.from_logits(
            info,
            next_token_logits=logits,
            draft_input=draft,
            draft_token_num=3,
            bs=2,
        )
        for support in (None, capture):
            with self.subTest(support=support is not None):
                rng_state = torch.random.get_rng_state().clone()
                draws = collect_spec_distribution_samples(
                    info,
                    next_token_logits=logits,
                    out_tokens=torch.tensor([[0, 2, 0], [1, 0, 2]]),
                    num_accept_tokens=torch.tensor([2, 3]),
                    positions=torch.tensor([[5, 6, 7], [11, 12, 13]]),
                    draft_input=draft,
                    sampling_mask_capture=support,
                )
                torch.testing.assert_close(torch.random.get_rng_state(), rng_state)
                reqs = [SimpleNamespace(customized_info=None) for _ in range(2)]
                host = draws.copy_to_host(torch.clone)
                # One correct draft plus replacement; two correct drafts plus bonus.
                host.consume(
                    SimpleNamespace(reqs=reqs),
                    [CommittedTokens(0, (0, 2)), CommittedTokens(0, (1, 0, 2))],
                )
                for row, length in enumerate((2, 3)):
                    encoded = encode_distribution_samples(64, reqs[row].customized_info)
                    self.assertEqual(encoded["shape"], [length, 64])
                    result = np.frombuffer(
                        pybase64.b64decode(encoded["token_ids_b64"]), dtype="<i4"
                    ).reshape(length, 64)
                    log_probs = np.frombuffer(
                        pybase64.b64decode(encoded["log_probs_b64"]), dtype="<f4"
                    ).reshape(length, 64)
                    expected = (
                        probs[row, :length].gather(1, torch.tensor(result).long()).log()
                    )
                    self.assertTrue(torch.isfinite(expected).all())
                    np.testing.assert_allclose(log_probs, expected.numpy(), atol=1e-6)
                first_draws = reqs[0].customized_info[DISTRIBUTION_SAMPLE_KEYS[0]][0]
                # A later step stops after one visible token; the other request emits none.
                host.consume(
                    SimpleNamespace(reqs=reqs), [CommittedTokens(2, (0,)), None]
                )
                self.assertEqual(
                    encode_distribution_samples(64, reqs[0].customized_info)["shape"],
                    [3, 64],
                )
                np.testing.assert_array_equal(
                    reqs[0].customized_info[DISTRIBUTION_SAMPLE_KEYS[0]][-1],
                    first_draws,
                )

        info.is_all_greedy = True
        info.sampling_distribution_samples = [4, 0]
        greedy = collect_spec_distribution_samples(
            info,
            next_token_logits=None,
            out_tokens=torch.tensor([[2, 0, 1], [0, 0, 0]]),
            num_accept_tokens=torch.tensor([3, 1]),
            positions=torch.arange(6),
            draft_input=draft,
            sampling_mask_capture=None,
        )
        self.assertEqual(greedy.rows, (0,))
        torch.testing.assert_close(
            greedy.token_ids[0],
            torch.tensor([[2] * 4, [0] * 4, [1] * 4], dtype=torch.int32),
        )
        torch.testing.assert_close(greedy.log_probs[0], torch.zeros(3, 4))


if __name__ == "__main__":
    unittest.main()
