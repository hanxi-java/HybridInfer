"""Build the GLM-5.4 MTP1 pair and inspect a HybridRSI diagnostic run."""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re


CASES = ((4096, 2048), (16384, 1024), (65536, 1024), (131072, 1024))
CONTEXT = max(n + m for n, m in CASES)


def _unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"duplicate JSON field: {key}")
        data[key] = value
    return data


def _read(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return data


def _digest(data):
    # Match hybridrsi.glm54._digest including its ASCII escaping.
    raw = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(raw.encode()).hexdigest()


def _fix(options, **fields):
    for name, expected in fields.items():
        value = options.setdefault(name, expected)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"expected {name}={expected!r}")


def make_pair(config):
    a = deepcopy(config)
    args = a.get("engine_args")
    if not isinstance(args, dict):
        raise ValueError("missing engine_args")
    for value in (a.get("model_id"), a.get("device"), a.get("topology"), args.get("model"),
                  args.get("dtype"), args.get("kv_cache_dtype")):
        if (not isinstance(value, str) or value.strip().lower() in {"", "auto", "unknown", "none", "null", "n/a", "tbd"}
                or "REPLACE_" in value.upper()):
            raise ValueError("declare model_id, device, topology, model, dtype and kv_cache_dtype")
    if ("quantization" not in args or type(args.get("enable_expert_parallel")) is not bool
            or type(args.get("seed")) is not int or not 0 <= args["seed"] < 2**32):
        raise ValueError("declare quantization, enable_expert_parallel and seed")
    tp, nodes, budget = args.get("tensor_parallel_size"), args.get("nnodes", 1), args.get("max_num_batched_tokens")
    if (any(type(n) is not int or n <= 0 for n in (tp, nodes, budget))
            or tp % nodes or "max_num_scheduled_tokens" in args):
        raise ValueError("expected valid TP, nnodes and only max_num_batched_tokens as the budget")
    if args.get("kv_transfer_config") is not None or args.get("load_format") == "dummy":
        raise ValueError("expected colocated prefill/decode with real weights and no external KV")
    if args.get("distributed_executor_backend", "mp") != "mp" or args.get("node_rank", 0) != 0:
        raise ValueError("expected controller on node 0 with mp")
    _fix(args, enforce_eager=False, enable_prefix_caching=False, enable_chunked_prefill=True,
         max_num_seqs=1, data_parallel_size=1, pipeline_parallel_size=1, stream_interval=1)
    if args.setdefault("per_request_spec_decode_metrics", "summary") not in ("summary", "detailed"):
        raise ValueError("per_request_spec_decode_metrics must be summary or detailed")
    graph = args.setdefault("compilation_config", {})
    spec = args.setdefault("speculative_config", {})
    if not isinstance(graph, dict) or not isinstance(spec, dict):
        raise ValueError("compilation_config and speculative_config must be JSON objects")
    _fix(graph, cudagraph_mode="FULL_DECODE_ONLY")
    for key in ("cudagraph_capture_sizes", "max_cudagraph_capture_size"):
        if args.get(key) is not None and graph.get(key) is not None:
            raise ValueError(f"duplicate {key} in engine_args and compilation_config")
    if (graph.get("decode_cudagraph_capture_request_sizes") == []
            or graph.get("max_decode_cudagraph_capture_requests") == 0
            or args.get("cudagraph_capture_sizes", graph.get("cudagraph_capture_sizes")) == []
            or args.get("max_cudagraph_capture_size", graph.get("max_cudagraph_capture_size")) in (0, 1)):
        raise ValueError("cannot capture a B1 two-token decode graph")
    _fix(spec, method="mtp", num_speculative_tokens=1)
    if (type(spec.get("enforce_eager", False)) is not bool
            or spec.get("num_speculative_tokens_per_batch_size") is not None
            or any(spec.get(k) is not None for k in ("synthetic_acceptance_rates", "synthetic_acceptance_length"))
            or spec.get("rejection_sample_method", "standard") != "standard"
            or spec.get("draft_sample_method", "greedy") != "greedy"):
        raise ValueError("expected fixed greedy MTP1 with standard verification and boolean enforce_eager")
    for length in (args.get("max_model_len"), spec.get("max_model_len", CONTEXT)):
        if type(length) is not int or length < CONTEXT:
            raise ValueError(f"max_model_len must be >= {CONTEXT}")
    spec["enforce_eager"] = True
    b = deepcopy(a)
    b["engine_args"]["speculative_config"]["enforce_eager"] = False
    return a, b


def acceptance(spec):
    """Use only engine proposal counts. One MTP1 step can accept zero or one draft."""
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ValueError("invalid spec")
    proposed = spec.get("num_draft_tokens")
    accepted = spec.get("num_accepted_draft_tokens")
    hist = spec.get("acceptance_histogram")
    if (type(spec.get("num_spec_tokens", 1)) is not int or spec.get("num_spec_tokens", 1) != 1
            or any(type(v) is not int or v < 0 for v in
                   (proposed, accepted, spec.get("num_spec_steps")) if v is not None)):
        raise ValueError("invalid MTP1 draft counts")
    if hist is not None:
        if (not isinstance(hist, list) or len(hist) != 2
                or any(type(v) is not int or v < 0 for v in hist)
                or spec.get("num_spec_steps", sum(hist)) != sum(hist)):
            raise ValueError("invalid MTP1 acceptance histogram")
        if accepted is None:
            accepted = hist[1]
        if accepted != hist[1]:
            raise ValueError("accepted count and histogram disagree")
    if proposed is None or accepted is None:
        return None
    steps = spec.get("num_spec_steps")
    if accepted > proposed or (hist and proposed > sum(hist)) or (steps is not None and proposed > steps):
        raise ValueError("invalid MTP1 draft counts")
    return dict(proposed=proposed, accepted=accepted, rate=accepted / proposed if proposed else None)


def trace_writer(config_path, output_path):
    """Optional rank-0 diagnostic callback after draft prefill returns, never during timing."""
    digest = _digest(_read(Path(config_path)))
    path = Path(output_path)
    with path.open("x", encoding="utf8") as f:
        print(json.dumps(dict(source="target_dependent_ar.prefill.returned", config_digest=digest)), file=f)

    def record(batch, desc):
        if batch.num_reqs != 1 or not batch.decode_graph_eligible or batch.num_tokens != 2:
            return
        with path.open("a", encoding="utf8") as f:
            print(json.dumps(dict(request_id=batch.req_ids[0], mode=desc.cg_mode.name)), file=f)

    return record


def _trace(path, digest, total):
    counts, ids = [Counter() for _ in range(total)], {}
    if path is None:
        return counts
    with path.open(encoding="utf-8-sig") as stream:
        if json.loads(stream.readline(), object_pairs_hook=_unique) != dict(
                source="target_dependent_ar.prefill.returned", config_digest=digest):
            raise ValueError("trace source or configuration mismatch")
        for line in stream:
            event = json.loads(line, object_pairs_hook=_unique)
            rid, mode = event["request_id"], event["mode"]
            match = re.fullmatch(r"glm54-(\d+)(?:-[0-9a-fA-F]{8})?", rid)
            if not match or int(match[1]) >= total or mode not in ("FULL", "NONE", "PIECEWISE"):
                raise ValueError("unexpected draft trace event")
            index = int(match[1])
            if ids.setdefault(index, rid) != rid:
                raise ValueError("mixed request IDs in trace")
            counts[index][mode] += 1
    return counts


def diagnose(config, report, trace=None):
    digest = _digest(config)
    if report.get("config_digest") != digest or config not in make_pair(config):
        raise ValueError("expected this run's generated MTP1 config")
    warmup, reps, results = report["warmup"], report["reps"], report["results"]
    if (type(warmup) is not int or warmup < 0 or type(reps) is not int or reps < 1
            or len(results) != len(CASES)):
        raise ValueError("expected four B1 cases with measured repetitions")
    counts = _trace(trace, digest, len(results) * (warmup + reps))
    cases = []
    for i, (row, (inputs, outputs)) in enumerate(zip(results, CASES)):
        if (row["length"] != inputs or row["batch_size"] != 1 or row["checked_tokens"] != reps * outputs
                or len(row["samples"]) != reps):
            raise ValueError("unexpected B1 case order, length or repetitions")
        samples = []
        for j, sample in enumerate(row["samples"]):
            if (sample["length"] != inputs or sample["max_tokens"] != outputs
                    or type(sample["hits"]) is not int or sample["hits"] != 0):
                raise ValueError("unexpected sample length or prefix cache evidence")
            index = i * (warmup + reps) + warmup + j
            modes = counts[index]
            samples.append(dict(request=index, acceptance=acceptance(sample.get("spec")),
                                draft_prefill_returns=dict(modes) or None,
                                replay_observed=modes["FULL"] > 0))
        cases.append(dict(case=row["case"], samples=samples))
    all_samples = [s for row in cases for s in row["samples"]]
    return dict(config_digest=digest, draft_eager=config["engine_args"]["speculative_config"]["enforce_eager"],
                replay_in_every_sample=all(s["replay_observed"] for s in all_samples),
                acceptance_in_every_sample=all(s["acceptance"] and s["acceptance"]["proposed"] for s in all_samples),
                cases=cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("make")
    make.add_argument("--config", required=True, type=Path)
    make.add_argument("--out-dir", required=True, type=Path)
    check = commands.add_parser("diagnose")
    check.add_argument("--config", required=True, type=Path)
    check.add_argument("--report", required=True, type=Path)
    check.add_argument("--trace", type=Path)
    options = parser.parse_args(argv)
    try:
        config = _read(options.config)
        if options.command == "make":
            pair = make_pair(config)
            hashes = [_digest(cfg) for cfg in pair]
            options.out_dir.mkdir(parents=True, exist_ok=False)
            for name, cfg, digest in zip(("A", "B"), pair, hashes):
                path = options.out_dir / f"{name}.json"
                with path.open("x", encoding="utf8", newline="\n") as f:
                    json.dump(cfg, f, indent=2, sort_keys=True, allow_nan=False)
                    f.write("\n")
                print(f"{path} config_digest={digest}")
        else:
            print(json.dumps(diagnose(config, _read(options.report), options.trace), indent=2))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
