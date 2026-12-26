"""Single-controller GLM-5.4 prefill and decode. No HTTP or per-request model load."""

import os
import math
import time
from copy import deepcopy
from itertools import count
from threading import TIMEOUT_MAX, Lock, Timer

from hybridinfer.core.timing import delivery_stats, round_timing


def _options(options):
    if set(options) - {"engine_args", "timeout_s"} or not isinstance(options.get("engine_args"), dict):
        raise ValueError("expected engine_args and optional timeout_s")
    timeout = options.get("timeout_s", 600)
    if type(timeout) not in (float, int) or not 0 < timeout <= TIMEOUT_MAX:
        raise ValueError("timeout_s must be a positive, representable duration")
    args = deepcopy(options["engine_args"])
    if not isinstance(args.get("model"), str) or not args["model"].strip():
        raise ValueError("engine_args.model must identify the GLM-5.4 checkpoint")
    if (args.get("data_parallel_size", 1) != 1 or args.get("pipeline_parallel_size", 1) != 1
            or args.get("data_parallel_size_local") not in (None, 1)
            or os.environ.get("VLLM_DP_SIZE", "1") != "1"):
        raise ValueError("the synchronous GLM-5.4 controller requires DP=1 and PP=1")
    if args.get("node_rank", 0) != 0 or "LOCAL_RANK" in os.environ or os.environ.get("WORLD_SIZE", "1") != "1":
        raise ValueError("start one controller on node 0 without torchrun; other TP nodes must be headless")
    nodes, tp = args.get("nnodes", 1), args.get("tensor_parallel_size", 1)
    if type(nodes) is not int or type(tp) is not int or nodes < 1 or tp < 1 or tp % nodes:
        raise ValueError("tensor_parallel_size must be a positive multiple of nnodes")
    if args.get("kv_transfer_config") is not None:
        raise ValueError("this worker owns colocated prefill and decode without external KV transfer")
    if args.setdefault("distributed_executor_backend", "mp") != "mp" or args.setdefault("stream_interval", 1) != 1:
        raise ValueError("expected the mp executor and stream_interval=1")
    args.setdefault("max_num_seqs", 1)
    args.setdefault("disable_log_stats", True)
    if not args.get("compilation_config"):
        args.setdefault("enforce_eager", True)
    if args.get("speculative_config"):
        args.setdefault("per_request_spec_decode_metrics", "summary")
    return args, timeout


class GLM54Worker:
    """Greedy raw-completion requests on a persistent TP engine.

    Strings use the tokenizer's ordinary completion encoding, without a chat
    template. Pass preformatted token IDs for exact replay. Only submission
    through final engine delivery is timed. Text decoding happens afterwards.
    """

    def __init__(self, options):
        args, self.timeout_s = _options(options)
        from vllm.engine.arg_utils import EngineArgs
        from vllm.inputs import tokens_input
        from vllm.sampling_params import RequestOutputKind, SamplingParams
        from vllm.v1.engine.llm_engine import LLMEngine

        self._tokens_input = tokens_input
        self._params = SamplingParams
        self._delta = RequestOutputKind.DELTA
        self._lock, self._ids, self._failed = Lock(), count(), False
        self.engine = engine = LLMEngine.from_engine_args(EngineArgs(**args), enable_multiprocessing=True)
        try:
            config = engine.vllm_config
            model, parallel = config.model_config, config.parallel_config
            if (config.device_config.device_type != "npu"
                    or model.architecture not in ("GlmLoopForCausalLM", "GlmLoopForConditionalGeneration")
                    or parallel.data_parallel_size != 1 or parallel.pipeline_parallel_size != 1
                    or parallel.tensor_parallel_size != args.get("tensor_parallel_size", 1)):
                raise RuntimeError("vLLM did not retain the requested GLM-5.4 NPU topology")
            self._capacity, self._vocab = model.max_model_len, model.get_vocab_size()
            self._tokenizer = None if args.get("skip_tokenizer_init") else engine.get_tokenizer()
            engine.engine_core.ensure_alive()
            engine.get_supported_tasks()  # Cache the synchronous utility call before timing requests.
        except BaseException:
            self.close()
            raise

    def health(self):
        if self.engine is None or self._failed:
            return False
        try:
            self.engine.engine_core.ensure_alive()
        except Exception:
            return False
        return True

    def close(self):
        with self._lock:
            if self.engine is not None:
                self.engine.engine_core.shutdown()
                self.engine = None

    def reset_prefix_cache(self):
        with self._lock:
            if not self.health():
                raise RuntimeError("GLM-5.4 worker is closed or unhealthy")
            return self.engine.reset_prefix_cache()

    def infer(self, request):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("GLM-5.4 worker already has an active request")
        try:
            if not self.health():
                raise RuntimeError("GLM-5.4 worker is closed or unhealthy")
            if set(request) - {"prompt", "max_tokens", "ignore_eos"}:
                raise ValueError("expected prompt, max_tokens and optional ignore_eos")
            ids = request.get("prompt")
            if isinstance(ids, str) and ids and self._tokenizer is not None:
                ids = self._tokenizer.encode(ids)
            if not isinstance(ids, list) or not ids or any(type(t) is not int or not 0 <= t < self._vocab for t in ids):
                raise ValueError("expected nonempty text with a tokenizer or a list of valid prompt token IDs")
            limit, ignore = request.get("max_tokens", 32), request.get("ignore_eos", False)
            if type(limit) is not int or limit <= 0 or type(ignore) is not bool:
                raise ValueError("invalid max_tokens or ignore_eos")
            if len(ids) + limit > self._capacity:
                raise ValueError("prompt plus max_tokens exceeds max_model_len")
            return self._run(list(ids), limit, ignore)
        finally:
            self._lock.release()

    def score(self, prompt_ids, output_ids):
        """Teacher-force a candidate trajectory on an independent, frozen engine.

        Raw log probabilities differ from logits by one constant per position.
        vLLM returns the observed prompt token as well as the top-1 token.
        """
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("GLM-5.4 worker already has an active request")
        try:
            if not self.health():
                raise RuntimeError("GLM-5.4 worker is closed or unhealthy")
            cfg = self.engine.vllm_config
            if (cfg.cache_config.enable_prefix_caching or cfg.speculative_config is not None
                    or cfg.model_config.logprobs_mode != "raw_logprobs"):
                raise ValueError("judge requires raw logprobs, no prefix cache and no speculation")
            for row in (prompt_ids, output_ids):
                if (not isinstance(row, list) or not row
                        or any(type(t) is not int or not 0 <= t < self._vocab for t in row)):
                    raise ValueError("invalid judge token IDs")
            ids = prompt_ids + output_ids
            if len(ids) + 1 > self._capacity:
                raise ValueError("reserve one extra context slot for the judge")
            scores = self._run(ids, 1, True, scoring=True)
            if len(scores) != len(ids):
                raise ValueError("incomplete prompt logprobs")
            gaps = []
            for i, token in enumerate(output_ids, len(prompt_ids)):
                row = scores[i]
                if (not row or token not in row or not any(v.rank == 1 for v in row.values())
                        or any(not math.isfinite(v.logprob) for v in row.values())):
                    raise ValueError(f"missing or invalid reference scores at position {i}")
                best = max(v.logprob for v in row.values() if v.rank == 1)
                if best < row[token].logprob:
                    raise ValueError("inconsistent reference rank")
                gaps.append(best - row[token].logprob)
            return gaps
        finally:
            self._lock.release()

    def _run(self, ids, limit, ignore, *, scoring=False):
        engine = self.engine
        prompt = self._tokens_input(ids)
        params = self._params(temperature=0.0, max_tokens=limit, ignore_eos=ignore,
                              detokenize=False, output_kind=self._delta,
                              **({"prompt_logprobs": 1} if scoring else {}))
        scores = []
        rid = f"glm54-{next(self._ids)}"
        output, deliveries, hits = [], [], None

        def expire():
            # vLLM 65ada0c4 SyncMPClient.get_output blocks on this queue and
            # propagates exceptions. A timed-out client must never be reused.
            self._failed = True
            engine.engine_core.outputs_queue.put_nowait(TimeoutError(f"{rid} exceeded {self.timeout_s}s"))

        timer = Timer(self.timeout_s, expire)
        timer.daemon = True
        timer.start()
        try:
            start = time.perf_counter_ns()
            engine.add_request(rid, prompt, params)
            while engine.has_unfinished_requests():
                rows = engine.step()
                stamp = time.perf_counter_ns()
                if self._failed or stamp - start > self.timeout_s * 1e9:
                    raise TimeoutError(f"{rid} exceeded {self.timeout_s}s")
                if not rows:
                    continue  # A chunk of prefill need not deliver any tokens.
                if len(rows) != 1 or rows[0].request_id != rid or len(rows[0].outputs) != 1:
                    raise RuntimeError("unexpected request or sequence in single-request GLM-5.4 output")
                row = rows[0]
                if scoring and row.prompt_logprobs:
                    scores.extend(row.prompt_logprobs)
                seq = row.outputs[0]
                if row.num_cached_tokens is not None:
                    if (type(row.num_cached_tokens) is not int
                            or not 0 <= row.num_cached_tokens <= len(ids)
                            or (hits is not None and hits != row.num_cached_tokens)):
                        raise RuntimeError("inconsistent prefix cache accounting across deliveries")
                    hits = row.num_cached_tokens
                if seq.token_ids:
                    deliveries.append((stamp, len(seq.token_ids)))
                    output.extend(seq.token_ids)
                if len(output) > limit:
                    raise RuntimeError("DELTA output exceeded max_tokens")
                if row.finished:
                    break
            else:
                raise RuntimeError("vLLM stopped without a final output")
            if (not output or seq.finish_reason not in ("stop", "length")
                    or ((ignore or seq.finish_reason == "length") and len(output) != limit)):
                raise RuntimeError(f"incomplete GLM-5.4 generation: {seq.finish_reason}")
            if any(type(t) is not int or not 0 <= t < self._vocab for t in output):
                raise RuntimeError("invalid generated token ID")
            if row.prompt_token_ids != ids:
                raise RuntimeError("prompt mismatch")
        except BaseException as exc:
            try:
                engine.abort_request([rid])
                if isinstance(exc, TimeoutError) or engine.has_unfinished_requests():
                    self._failed = True
            except Exception:
                self._failed = True
            raise
        finally:
            timer.cancel()
            timer.join()
        if self._failed:
            raise TimeoutError(f"{rid} exceeded {self.timeout_s}s")
        if scoring:
            if hits != 0:
                raise ValueError("require known zero judge prefix cache hits")
            return scores
        spec = seq.spec_decode_metrics.to_dict() if seq.spec_decode_metrics is not None else None
        metrics = delivery_stats(deliveries, start, stamp, len(output))
        metrics["packets"] = [[(when - start) / 1e6, size] for when, size in deliveries]
        metrics.update(round_timing(metrics["packets"], spec, engine=True))
        text = self._tokenizer.decode(output, skip_special_tokens=True) if self._tokenizer is not None else ""
        return dict(prompt_ids=ids, token_ids=output, hits=hits, metrics=metrics, text=text,
                    spec=spec, finish_reason=seq.finish_reason)


def create(options):
    return GLM54Worker(options)
