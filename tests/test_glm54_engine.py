"""CPU-only checks of the GLM-5.4 controller, including a blocked engine step."""

import os
import sys
import unittest
from queue import Queue
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from hybridinfer.backends.glm54 import engine


def packet(ids, *, rid="glm54-0", prompt=(1, 2), reason=None, hits=None, spec=None):
    seq = NS(token_ids=ids, finish_reason=reason, spec_decode_metrics=spec)
    return [NS(request_id=rid, outputs=[seq], num_cached_tokens=hits, finished=reason is not None,
               prompt_token_ids=list(prompt))]


class GLM54Controller(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.backend = Mock()
        self.backend.engine_core.outputs_queue = Queue()
        self.backend.vllm_config = NS(
            model_config=NS(architecture="GlmLoopForCausalLM", max_model_len=32, get_vocab_size=lambda: 256),
            device_config=NS(device_type="npu"),
            parallel_config=NS(data_parallel_size=1, pipeline_parallel_size=1, tensor_parallel_size=16),
        )
        self.backend.has_unfinished_requests.return_value = True
        self.backend.get_tokenizer.return_value = NS(
            encode=lambda text: [1, 2], decode=lambda ids, **kw: "".join(map(chr, ids)))
        self.launch = Mock(return_value=self.backend)
        self.options = {"engine_args": {"model": "/model", "tensor_parallel_size": 16, "nnodes": 2}}
        self.modules = {
            "vllm.engine.arg_utils": NS(EngineArgs=NS),
            "vllm.inputs": NS(tokens_input=lambda ids: {"type": "token", "prompt_token_ids": ids}),
            "vllm.sampling_params": NS(RequestOutputKind=NS(DELTA="delta"), SamplingParams=NS),
            "vllm.v1.engine.llm_engine": NS(LLMEngine=NS(from_engine_args=self.launch)),
        }

    def make(self):
        with patch.dict(sys.modules, self.modules):
            worker = engine.create(self.options)
        self.addCleanup(worker.close)
        return worker

    def test_factory_checks_topology_before_launch(self):
        from hybridinfer.core.factory import create

        with self.assertRaisesRegex(ValueError, "DP=1"):
            create({"model": "glm54", "backend": "vllm_ascend",
                    "engine_args": {"model": "/model", "data_parallel_size": 2}})

    def test_reuse_and_timing(self):
        self.options["engine_args"]["enable_prefix_caching"] = True
        self.options["engine_args"]["speculative_config"] = {"method": "mtp", "num_speculative_tokens": 2}
        worker = self.make()
        args = self.launch.call_args.args[0]
        self.assertTrue(self.launch.call_args.kwargs["enable_multiprocessing"])
        self.assertEqual((args.stream_interval, args.per_request_spec_decode_metrics), (1, "summary"))
        self.assertNotIn("stream_interval", self.options["engine_args"])
        spec = NS(to_dict=lambda: {"acceptance_histogram": [0, 0, 1], "num_spec_steps": 1})
        self.backend.step.side_effect = [
            [], packet([65], hits=0), packet([66, 67, 68], reason="length", spec=spec),
            packet([69], rid="glm54-1", reason="stop", hits=1),
        ]
        with patch.object(engine.time, "perf_counter_ns", side_effect=[0, 1000000, 3000000, 9000000]):
            result = worker.infer({"prompt": "abc", "max_tokens": 4, "ignore_eos": True})
        self.assertEqual((result["prompt_ids"], result["token_ids"], result["text"]), ([1, 2], [65, 66, 67, 68], "ABCD"))
        self.assertEqual((result["hits"], result["spec"]), (0, spec.to_dict()))
        stats = result["metrics"]
        self.assertEqual((stats["ttft_ms"], stats["tpot_ms"], stats["itl_ms"]), (3, 2, 6))
        self.assertEqual(stats["packets"], [[3, 1], [9, 3]])
        self.assertEqual((stats["token_gap_p50_ms"], stats["token_gap_p95_ms"]), (0, 6))
        rid, prompt, params = self.backend.add_request.call_args.args
        self.assertEqual((rid, prompt["prompt_token_ids"], params.output_kind), ("glm54-0", [1, 2], "delta"))
        self.assertTrue(params.ignore_eos)
        self.assertFalse(params.detokenize)
        next_result = worker.infer({"prompt": [1, 2], "max_tokens": 4})
        self.assertEqual((next_result["hits"], next_result["finish_reason"]), (1, "stop"))
        self.assertIsNone(next_result["metrics"]["tpot_ms"])
        self.assertIsNone(next_result["spec"])
        self.launch.assert_called_once()
        self.backend.reset_prefix_cache.assert_not_called()
        worker.reset_prefix_cache()
        self.backend.reset_prefix_cache.assert_called_once()
        worker.close()
        worker.close()
        self.backend.engine_core.shutdown.assert_called_once()
        self.assertFalse(worker.health())

    def test_token_only_and_invalid_requests(self):
        self.options["engine_args"]["skip_tokenizer_init"] = True
        worker = self.make()
        self.backend.get_tokenizer.assert_not_called()
        for request in ({"prompt": []}, {"prompt": [True]}, {"prompt": [256]}, {"prompt": "text"},
                        {"prompt": [1, 2], "max_tokens": 31}, {"prompt": [1], "max_tokens": True},
                        {"prompt": [1], "ignore_eos": "yes"}, {"prompt": [1], "temperature": 1}):
            with self.subTest(request=request), self.assertRaises(ValueError):
                worker.infer(request)
        self.backend.add_request.assert_not_called()
        self.backend.step.return_value = packet([65], reason="length")
        self.assertEqual(worker.infer({"prompt": [1, 2], "max_tokens": 1})["text"], "")
        self.assertFalse(hasattr(self.launch.call_args.args[0], "per_request_spec_decode_metrics"))

    def make_judge(self):
        cfg = self.backend.vllm_config
        cfg.cache_config = NS(enable_prefix_caching=False)
        cfg.speculative_config = None
        cfg.model_config.logprobs_mode = "raw_logprobs"
        return self.make()

    def test_score_teacher_forces_after_a_flip(self):
        worker = self.make_judge()
        result = packet([7], prompt=(1, 2, 8, 9), hits=0, reason="length")
        result[0].prompt_logprobs = [
            None, {2: NS(logprob=-100, rank=2)},
            {7: NS(logprob=-2., rank=1), 8: NS(logprob=-2.25, rank=2)},
            {9: NS(logprob=-3., rank=1)},
        ]
        self.backend.step.return_value = result
        self.assertEqual(worker.score([1, 2], [8, 9]), [.25, 0])
        _, prompt, params = self.backend.add_request.call_args.args
        self.assertEqual(prompt["prompt_token_ids"], [1, 2, 8, 9])
        self.assertEqual((params.prompt_logprobs, params.max_tokens), (1, 1))

    def test_score_requires_all_finite_positions_and_top1(self):
        worker = self.make_judge()
        for i, tail in enumerate(([], [None], [{8: NS(logprob=0., rank=2)}],
                                  [{8: NS(logprob=float("nan"), rank=1)}],
                                  [{7: NS(logprob=-1., rank=1)}])):
            result = packet([1], rid=f"glm54-{i}", prompt=(1, 8), hits=0, reason="length")
            result[0].prompt_logprobs = [None, *tail]
            self.backend.step.return_value = result
            with self.assertRaises(ValueError):
                worker.score([1], [8])

    def test_score_refuses_invalid_judge_or_ids(self):
        worker = self.make_judge()
        for bad in ([], [True], [-1], [256], [0] * 31):
            with self.assertRaises(ValueError):
                worker.score([1], bad)
        cfg = self.backend.vllm_config
        for obj, key, bad in ((cfg, "speculative_config", {}),
                              (cfg.cache_config, "enable_prefix_caching", True),
                              (cfg.model_config, "logprobs_mode", "processed_logits")):
            with patch.object(obj, key, bad), self.assertRaises(ValueError):
                worker.score([1], [8])
        self.backend.add_request.assert_not_called()

    def test_invalid_topology_rejected_before_launch(self):
        for change in ({"node_rank": 1}, {"data_parallel_size": 2}, {"pipeline_parallel_size": 2},
                       {"stream_interval": 2}, {"distributed_executor_backend": "ray"}, {"kv_transfer_config": {}}):
            with patch.dict(self.options["engine_args"], change), self.assertRaises(ValueError):
                self.make()
        with patch.dict(os.environ, VLLM_DP_SIZE="2"), self.assertRaises(ValueError):
            self.make()
        self.launch.assert_not_called()

    def test_wrong_model_closed(self):
        self.backend.vllm_config.model_config.architecture = "OtherForCausalLM"
        with self.assertRaises(RuntimeError):
            self.make()
        self.backend.engine_core.shutdown.assert_called_once()

    def test_bad_delivery_aborts_and_allows_clean_retry(self):
        worker = self.make()
        self.backend.has_unfinished_requests.side_effect = [True, False, True]
        self.backend.step.side_effect = [packet([1], reason="stop"), packet([3, 4], rid="glm54-1", reason="length")]
        request = {"prompt": [1, 2], "max_tokens": 2, "ignore_eos": True}
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            worker.infer(request)
        self.backend.abort_request.assert_called_once_with(["glm54-0"])
        self.assertTrue(worker.health())
        self.assertEqual(worker.infer(request)["token_ids"], [3, 4])

    def test_unfinished_or_foreign_request_poison_worker(self):
        worker = self.make()
        self.backend.step.return_value = packet([1], rid="foreign", reason="length")
        with self.assertRaisesRegex(RuntimeError, "unexpected"):
            worker.infer({"prompt": [1, 2], "max_tokens": 1})
        self.assertFalse(worker.health())

    def test_later_zero_cannot_hide_a_cache_hit(self):
        worker = self.make()
        self.backend.step.side_effect = [packet([1], hits=2), packet([2], hits=0, reason="length")]
        with self.assertRaisesRegex(RuntimeError, "cache accounting"):
            worker.infer({"prompt": [1, 2], "max_tokens": 2})
        self.backend.abort_request.assert_called_once()

    def test_timeout_wakes_sync_mp_queue(self):
        self.options["timeout_s"] = 0.05
        worker = self.make()

        def step():
            raise self.backend.engine_core.outputs_queue.get(timeout=2)

        self.backend.step.side_effect = step
        with self.assertRaises(TimeoutError):
            worker.infer({"prompt": [1, 2], "max_tokens": 1})
        self.backend.abort_request.assert_called_once_with(["glm54-0"])
        self.assertFalse(worker.health())
