"""Check both ranks, run a two-node smoke test, or serve the secondary TP node."""

import argparse
import json
import os
import signal
from hashlib import sha256
from ipaddress import IPv4Address
from pathlib import Path

from .engine import _options, create


def node_options(cfg, rank):
    args, _ = _options({"engine_args": cfg["engine_args"]})
    if type(rank) is not int or rank not in (0, 1) or args.get("nnodes") != 2:
        raise ValueError("expected a two-node config with controller rank 0")
    if args.get("tensor_parallel_size") != 16 or args.get("data_parallel_backend", "mp") != "mp":
        raise ValueError("expected TP16 with mp on two 8-card nodes")
    if any(args.get(k, 1) != 1 for k in ("prefill_context_parallel_size", "decode_context_parallel_size")):
        raise ValueError("this two-node experiment requires PCP=DCP=1")
    addr = IPv4Address(args.get("master_addr", "127.0.0.1"))
    port = args.get("master_port")
    if (addr.is_loopback or addr.is_multicast or addr.is_unspecified or addr.is_reserved
            or type(port) is not int or not 1024 <= port <= 65535):
        raise ValueError("provide an explicit inter-node master_addr and master_port")
    if args.get("load_format") == "dummy" or args.get("enable_prefix_caching") is not False:
        raise ValueError("use real weights with prefix caching disabled")
    args["node_rank"] = rank
    return args


def secondary(args):
    # Mirrors vLLM 65ada0c4 entrypoints/cli/serve.py:218-233 with the
    # same EngineArgs and UsageContext as the synchronous controller.
    from vllm.engine.arg_utils import EngineArgs
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    config = EngineArgs(**args).create_engine_config(UsageContext.ENGINE_CONTEXT, headless=True)
    parallel = config.parallel_config
    if (parallel.node_rank_within_dp != 1 or parallel.tensor_parallel_size != 16
            or parallel.data_parallel_size != 1 or config.device_config.device_type != "npu"):
        raise RuntimeError("invalid secondary topology")
    executor = MultiprocExecutor(config, monitor_workers=False)
    try:
        executor.start_worker_monitor(inline=True)
    finally:
        executor.shutdown()


def smoke(args):
    worker = create({"engine_args": args})
    try:
        answer = worker.infer({"prompt": [14978], "max_tokens": 8, "ignore_eos": True})
        if len(answer["token_ids"]) != 8 or answer["hits"] != 0:
            raise RuntimeError("unexpected output length or cache hits")
        return {"tokens": answer["token_ids"], "hits": answer["hits"], "status": "smoke only"}
    finally:
        worker.close()


def _terminate(*_):
    raise SystemExit(143)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--rank", required=True, type=int, choices=(0, 1))
    parser.add_argument("--run", action="store_true", help="without this flag only validate and preview")
    opts = parser.parse_args()
    cfg = json.loads(opts.config.read_text(encoding="utf-8-sig"))
    args = node_options(cfg, opts.rank)
    raw = json.dumps(cfg, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    print(json.dumps(dict(rank=opts.rank, config_digest=sha256(raw).hexdigest(),
                          action="headless" if opts.rank else "smoke", run=opts.run)), flush=True)
    if not opts.run:
        return
    import torch
    import torch_npu  # noqa: F401

    local_ip = os.environ.get("VLLM_HOST_IP")
    if (not local_ip or os.environ.get("HCCL_IF_IP") != local_ip
            or (local_ip == args["master_addr"]) != (opts.rank == 0)):
        raise ValueError("set VLLM_HOST_IP and HCCL_IF_IP to this node's address")
    if torch.npu.device_count() != 8:
        raise RuntimeError("this experiment needs eight visible, allocated NPUs on each node")
    signal.signal(signal.SIGTERM, _terminate)
    if opts.rank:
        secondary(args)
    else:
        print(json.dumps(smoke(args)))


if __name__ == "__main__":
    main()
