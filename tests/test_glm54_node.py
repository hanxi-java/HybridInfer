"""Exercise orchestration without loading a model or touching a device."""

import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from hybridinfer.backends.glm54 import node


class NodeTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.cfg = dict(engine_args=dict(model="/model", nnodes=2, tensor_parallel_size=16,
                                         master_addr="192.0.2.5", master_port=29500, enable_prefix_caching=False))

    def test_only_rank_changes(self):
        primary, second = [node.node_options(self.cfg, i) for i in range(2)]
        self.assertEqual(primary, dict(second, node_rank=0))
        self.assertEqual(second["node_rank"], 1)
        self.assertNotIn("node_rank", self.cfg["engine_args"])

    def test_invalid(self):
        for bad in ({"master_addr": "127.0.0.1"}, {"master_port": 0}, {"tensor_parallel_size": 8},
                    {"nnodes": 1}, {"load_format": "dummy"}, {"node_rank": 1}, {"data_parallel_backend": "ray"}):
            with patch.dict(self.cfg["engine_args"], bad), self.assertRaises(ValueError):
                node.node_options(self.cfg, 1)

    def test_secondary(self):
        args = Mock()
        args.return_value.create_engine_config.return_value = NS(
            parallel_config=NS(node_rank_within_dp=1, tensor_parallel_size=16, data_parallel_size=1),
            device_config=NS(device_type="npu"))
        executor = Mock()
        modules = {"vllm.engine.arg_utils": NS(EngineArgs=args),
                   "vllm.usage.usage_lib": NS(UsageContext=NS(ENGINE_CONTEXT="engine")),
                   "vllm.v1.executor.multiproc_executor": NS(MultiprocExecutor=executor)}
        with patch.dict(sys.modules, modules):
            node.secondary(node.node_options(self.cfg, 1))
        args.return_value.create_engine_config.assert_called_once_with("engine", headless=True)
        executor.return_value.start_worker_monitor.assert_called_once_with(inline=True)
        executor.return_value.shutdown.assert_called_once()

    def test_short_smoke_closes_on_failure(self):
        with patch.object(node, "create") as create:
            create.return_value.infer.return_value = dict(token_ids=[1] * 8, hits=1)
            with self.assertRaises(RuntimeError):
                node.smoke(node.node_options(self.cfg, 0))
            create.return_value.close.assert_called_once()
