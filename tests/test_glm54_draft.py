"""CPU-only MTP1 config and trace contract tests. All events here are simulated."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest


# The standalone tool also runs where importing the package would load torch.
module = spec_from_file_location("draft", Path(__file__).parents[1] / "hybridinfer/backends/glm54/draft.py")
draft = module_from_spec(module)
module.loader.exec_module(draft)


class DraftTests(unittest.TestCase):
    def test_mtp1_proposals_cannot_exceed_steps_without_histogram(self):
        with self.assertRaises(ValueError):
            draft.acceptance(dict(num_spec_steps=1, num_draft_tokens=20, num_accepted_draft_tokens=10))

    def setUp(self):
        temp = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = dict(model_id="test-权重", topology="TP8", device="mock",
                        engine_args=dict(model="/fixture", max_model_len=132096, seed=7,
                                         tensor_parallel_size=8, dtype="bfloat16", quantization=None,
                                         kv_cache_dtype="bfloat16", enable_expert_parallel=False,
                                         max_num_batched_tokens=4096, compilation_config={"mode": 3},
                                         speculative_config={"use_local_argmax_reduction": True}))
        self.base = self.root / "base.json"
        self.base.write_text(json.dumps(self.cfg), encoding="utf8")
        self.a, self.b = draft.make_pair(self.cfg)
        self.trace = self.root / "events.jsonl"
        self.conf = self.root / "config.json"
        self.conf.write_text(json.dumps(self.b), encoding="utf8")
        self.report = dict(config_digest=draft._digest(self.b), warmup=1, reps=1, results=[
            dict(case=str(n), batch_size=1, length=n, checked_tokens=m,
                 samples=[dict(length=n, max_tokens=m, hits=0, spec=dict(num_draft_tokens=6, num_accepted_draft_tokens=2),
                               metrics=dict(packets=[[1.0, 1], [2.0, 2], [3.0, 2]]))])
            for n, m in draft.CASES])

    def test_single_variable_and_no_aliasing(self):
        self.assertEqual(json.loads(self.base.read_text()), self.cfg)
        args = self.a["engine_args"]
        self.assertFalse(args["enforce_eager"])
        self.assertFalse(args["enable_prefix_caching"])
        self.assertEqual(args["compilation_config"], dict(mode=3, cudagraph_mode="FULL_DECODE_ONLY"))
        self.assertEqual(args["speculative_config"], dict(method="mtp", num_speculative_tokens=1,
                         enforce_eager=True, use_local_argmax_reduction=True))
        args["speculative_config"]["enforce_eager"] = False
        self.assertEqual(self.a, self.b)
        args["compilation_config"]["mode"] = 0
        self.assertEqual(self.b["engine_args"]["compilation_config"]["mode"], 3)

    def test_reject_conflicts(self):
        for change in (dict(max_model_len=132095), dict(max_model_len=True), dict(enforce_eager=True),
                       dict(kv_cache_dtype="auto"), dict(seed=False), dict(max_num_scheduled_tokens=4096),
                       dict(enable_prefix_caching=True), dict(enable_chunked_prefill=False),
                       dict(kv_transfer_config={}), dict(model="REPLACE_MODEL_PATH"), dict(max_num_seqs=2),
                       dict(per_request_spec_decode_metrics="none"), dict(compilation_config="FULL"),
                       dict(compilation_config=dict(cudagraph_mode="FULL")),
                       dict(compilation_config=dict(decode_cudagraph_capture_request_sizes=[])),
                       dict(compilation_config=dict(cudagraph_capture_sizes=[2]), cudagraph_capture_sizes=[2]),
                       *(dict(speculative_config=s) for s in (
                           dict(method="ngram"), dict(num_speculative_tokens=2), dict(max_model_len=65536),
                           dict(enforce_eager=0), dict(num_speculative_tokens=True),
                           dict(rejection_sample_method="synthetic"), dict(num_speculative_tokens_per_batch_size=[])))):
            config = deepcopy(self.cfg)
            config["engine_args"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                draft.make_pair(config)

    def test_cli_reproducible_no_overwrite_or_duplicate_fields(self):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            for name in ("one", "two"):
                args = ["make", "--config", str(self.base), "--out-dir", str(self.root / name)]
                draft.main(args)
            with self.assertRaises(SystemExit):
                draft.main(args)
            for name in ("A.json", "B.json"):
                self.assertEqual((self.root / "one" / name).read_bytes(), (self.root / "two" / name).read_bytes())
            self.base.write_text('{"engine_args":{}, "engine_args":{}}')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                draft._read(self.base)

    def test_acceptance_denominator_and_inconsistent_counts(self):
        self.assertIsNone(draft.acceptance(None))
        self.assertIsNone(draft.acceptance(dict(acceptance_histogram=[1, 3])))
        self.assertIsNone(draft.acceptance(dict(num_draft_tokens=0, num_accepted_draft_tokens=0))["rate"])
        stats = dict(acceptance_histogram=[3, 2], num_spec_steps=5, num_draft_tokens=4)
        self.assertEqual(draft.acceptance(stats), dict(proposed=4, accepted=2, rate=0.5))
        for change in (dict(num_spec_steps=2), dict(num_draft_tokens=True), dict(num_accepted_draft_tokens=3),
                       dict(acceptance_histogram=[1, 2, 3]), dict(num_draft_tokens=1), dict(num_spec_tokens=2)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                draft.acceptance({**stats, **change})

    def test_no_inference_from_delivery_packets(self):
        self.report["results"][1]["samples"][0]["spec"] = None
        report = self.root / "report.json"
        report.write_text(json.dumps(self.report))
        with redirect_stdout(io.StringIO()) as output:
            draft.main(["diagnose", "--config", str(self.conf), "--report", str(report)])
        diagnostics = json.loads(output.getvalue())
        self.assertFalse(diagnostics["acceptance_in_every_sample"])
        self.assertFalse(diagnostics["replay_in_every_sample"])
        self.assertIsNone(diagnostics["cases"][0]["samples"][0]["draft_prefill_returns"])
        self.assertIsNone(diagnostics["cases"][1]["samples"][0]["acceptance"])

    def test_returned_replay_by_real_request_excluding_warmup(self):
        record = draft.trace_writer(self.conf, self.trace)
        for i in range(8):
            batch = NS(num_reqs=1, num_tokens=2, req_ids=[f"glm54-{i}-1234abcd"], decode_graph_eligible=True)
            record(batch, NS(cg_mode=NS(name="NONE" if i == 7 else "FULL")))
        full = NS(cg_mode=NS(name="FULL"))
        batch.decode_graph_eligible = False
        record(batch, full)
        check = draft.diagnose(self.b, self.report, self.trace)
        self.assertFalse(check["replay_in_every_sample"])
        self.assertTrue(check["acceptance_in_every_sample"])
        self.assertEqual(check["cases"][-1]["samples"][0]["draft_prefill_returns"], {"NONE": 1})
        batch.decode_graph_eligible = True
        record(batch, full)
        self.assertTrue(draft.diagnose(self.b, self.report, self.trace)["replay_in_every_sample"])
        with self.assertRaises(ValueError):
            draft.diagnose(self.a, dict(self.report, config_digest=draft._digest(self.a)), self.trace)
        batch.req_ids[0] = "glm54-7-deadbeef"
        record(batch, full)
        with self.assertRaises(ValueError):
            draft.diagnose(self.b, self.report, self.trace)

    def test_reject_incorrect_runs(self):
        with self.assertRaises(ValueError):
            draft.diagnose(self.a, self.report)
        self.report["results"][0]["samples"][0]["hits"] = None
        with self.assertRaises(ValueError):
            draft.diagnose(self.b, self.report)
        self.report["results"][0]["samples"][0]["hits"] = 0
        self.report["results"][0]["checked_tokens"] = 1024
        with self.assertRaises(ValueError):
            draft.diagnose(self.b, self.report)


if __name__ == "__main__":
    unittest.main()
