import unittest

from hybridinfer.fitness import LocalWorker


class TestLocalFitness(unittest.TestCase):
    def test_teacher_forcing_matches_independent_prefixes(self):
        # Include a non-greedy first token, partial tiles and multiple chunks.
        worker = LocalWorker(dict(prefill_chunk=7, window=4, seed=13))
        self.addCleanup(worker.close)
        prompt = [5, 9, 2, 7, 3, 4, 1]
        output = [7, 4, 0, 3, 2, 8, 1, 3, 8]
        gaps = worker.score(prompt, output)
        self.assertEqual(len(gaps), len(output))
        self.assertGreater(gaps[0], 0)
        for i, token in enumerate(output):
            prefix = prompt + output[:i]
            single = worker.score(prefix, [token])[0]
            self.assertAlmostEqual(gaps[i], single, places=5)
            self.assertAlmostEqual(worker.score(prefix, output[i:])[0], single, places=5)

    def test_infer_score_does_not_reuse_candidate_state(self):
        trial = LocalWorker(dict(prefill_chunk=5), packed_decode=True)
        judge = LocalWorker({})
        self.addCleanup(trial.close)
        self.addCleanup(judge.close)
        self.assertEqual(trial.identity(), judge.identity())
        request = dict(prompt=list(range(38)), max_tokens=11, ignore_eos=True)
        for _ in range(2):
            result = trial.infer(request)
            self.assertEqual(result["hits"], 0)
            self.assertEqual(len(result["metrics"]["packets"]), 11)
            gaps = judge.score(request["prompt"], result["token_ids"])
            self.assertEqual(len(gaps), 11)
            self.assertLess(max(gaps), 1e-5)
        self.assertFalse(judge.engine.active_ids)

    def test_invalid_ids_and_context(self):
        judge = LocalWorker(dict(max_seq_len=8))
        self.addCleanup(judge.close)
        for bad in ([], [True], [256], [-1], [1] * 8):
            with self.assertRaises(ValueError):
                judge.score([1], bad)
