"""Mechanism checks for the first two-die integration path.

Run: .venv/bin/python -m unittest discover -s evaluation/serving/integration -v
"""

from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.kernel.d2d import D2DParameters, ring_service_ns
from src.kernel.hardware_spec import HWSpec
from src.kernel.kernel_spec import KernelKind, KernelSpec, PhysicalTransferConfig
from src.kernel.resource_usage import kernel_link_usage
from src.serving.deployment.deployment_config import CollectiveConfig
from src.serving.deployment.integration_config import load_integration_config
from src.serving.kernel_lowering.kernel_predict import KernelPredictionMemo
from evaluation.serving.experiments.experiment_plan import simulation_explicit_input_files


ROOT = Path(__file__).resolve().parents[3]


def kernel(parameters, operation="all_reduce", digest="a" * 64):
    return KernelSpec(kind=KernelKind.COMMUNICATION, hardware_id="nvidia_a800", shape={},
        transfer=PhysicalTransferConfig(algorithm="ring", bytes=1000,
            direction="collective", link="d2d", topology="ring", participants=(0, 1),
            operation=operation, bytes_semantics="per_rank_input", ring_order=(0, 1),
            reduction="sum" if operation == "all_reduce" else None,
            backend="analytical_d2d_v1", resource_id="d2d:test:fabric",
            backend_config_sha256=digest, d2d_parameters=parameters))


class D2DChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hardware = HWSpec(ROOT / "configs/hardware/nvidia_a800.yaml")
        cls.parameters = D2DParameters(1e9, 10, 5)
        cls.raw = json.loads((ROOT / "configs/integration/two_die_baseline.json").read_text())

    def load(self, raw):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "integration.json"
            path.write_text(json.dumps(raw))
            return load_integration_config(path)

    def test_dependent_rounds_and_one_operation_startup(self):
        self.assertEqual(ring_service_ns("all_reduce", 1000, self.parameters), 1025)
        self.assertEqual(ring_service_ns("all_gather", 1000, self.parameters), 1015)

    def test_bandwidth_infinite_limit_retains_round_latencies(self):
        self.assertAlmostEqual(ring_service_ns("all_reduce", 1000, D2DParameters(1e30, 10, 5)), 25)

    def test_latency_free_service_is_payload_over_bandwidth(self):
        self.assertEqual(ring_service_ns("all_gather", 40960, D2DParameters(200e9, 0, 0)), 204.8)

    def test_invalid_numbers_and_immutable_parameters(self):
        for name in ("bandwidth_bytes_per_s", "one_way_latency_ns", "startup_latency_ns"):
            for value in (-1, True, float("nan"), float("inf"), "20ns"):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    replace(self.parameters, **{name: value})
        with self.assertRaises(ValueError):
            replace(self.parameters, bandwidth_bytes_per_s=0)
        with self.assertRaises(FrozenInstanceError):
            self.parameters.one_way_latency_ns = 100

    def test_mapping_and_canonical_fingerprint(self):
        first = self.load(self.raw)
        reordered = json.loads(json.dumps(self.raw))
        reordered["chiplets"].reverse()
        self.assertEqual(first.config_sha256, self.load(reordered).config_sha256)
        reordered["fabric"]["one_way_latency_ns"] += 1
        self.assertNotEqual(first.config_sha256, self.load(reordered).config_sha256)

    def test_invalid_topology_fields_and_rank_mapping(self):
        for mutate in (
            lambda d: d.update(schema_version=True),
            lambda d: d["fabric"].update(kind="mesh"),
            lambda d: d["fabric"].update(unrecognized_bandwidth=1),
            lambda d: d["chiplets"][1].update(rank=0),
            lambda d: d["chiplets"][1].update(die_id="compute0"),
            lambda d: d["provenance"].update(description=""),
        ):
            raw = json.loads(json.dumps(self.raw)); mutate(raw)
            with self.assertRaises(ValueError):
                self.load(raw)

    def test_duplicate_json_keys_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "integration.json"
            path.write_text('{"schema_version":1,"schema_version":1}')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_integration_config(path)

    def test_transfer_scope_is_two_ranks(self):
        transfer = kernel(self.parameters).transfer
        for changes in ({"participants": (0, 1, 2)}, {"d2d_parameters": None},
                        {"backend_config_sha256": None}, {"link": "nvlink"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(transfer, **changes)

    def test_d2d_cannot_be_smuggled_into_vendor_backend(self):
        with self.assertRaises(ValueError):
            replace(kernel(self.parameters).transfer, backend="analytical_roofline_v1")
        with self.assertRaises(ValueError):
            CollectiveConfig("all_reduce", "ring", "nvlink", "ring", "vendor:fabric",
                "analytical_roofline_v1", d2d_parameters=self.parameters)

    def test_memo_separates_parameters_even_with_same_declared_digest(self):
        memo = KernelPredictionMemo()
        original = kernel(self.parameters)
        slower = kernel(replace(self.parameters, bandwidth_bytes_per_s=0.5e9))
        first = memo.predict(original, self.hardware, "roofline")
        second = memo.predict(slower, self.hardware, "roofline")
        self.assertAlmostEqual(first.t_total_s, 1025e-9)
        self.assertAlmostEqual(second.t_total_s, 2025e-9)
        self.assertIs(memo.predict(original, self.hardware, "roofline"), first)
        self.assertEqual(memo.miss_count, 2)
        self.assertEqual(memo.hit_count, 1)

    def test_d2d_does_not_invoke_nvlink_custom_service(self):
        with patch.object(HWSpec, "custom_all_reduce_service_ns", side_effect=AssertionError("vendor path")):
            value = KernelPredictionMemo().predict(kernel(self.parameters), self.hardware, "roofline")
        self.assertAlmostEqual(value.t_total_s, 1025e-9)

    def test_report_capacity_uses_integration(self):
        usage = kernel_link_usage(kernel(self.parameters), self.hardware)
        self.assertEqual(usage["capacity_bytes_per_s"], 1e9)
        self.assertEqual(usage["wire_bytes_per_endpoint"], 1000)

    def test_explicit_input_tracking(self):
        path = str(ROOT / "configs/integration/two_die_baseline.json")
        receipt = simulation_explicit_input_files({"integration-config": path})
        self.assertEqual(receipt["files"]["integration-config"][0]["status"], "file")
        self.assertEqual(len(receipt["files"]["integration-config"][0]["provenance"]["sha256"]), 64)

    def test_parameters_survive_artifact_serialization(self):
        from evaluation.serving.simulation.execution_artifact import _physical_transfer_manifest
        manifest = _physical_transfer_manifest(kernel(self.parameters).transfer)
        self.assertEqual(manifest["d2d_parameters"]["one_way_latency_ns"], 10)
        self.assertEqual(manifest["backend_config_sha256"], "a" * 64)

    def test_summary_rejects_a_different_experiment_manifest(self):
        from evaluation.serving.integration.evaluate_d2d import summarize
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"cells": [{"id": "case", "simulation": {}}]}))
            case = root / "case"
            case.mkdir()
            (case / "command_manifest.json").write_text(json.dumps({"manifest_sha256": "0" * 64}))
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                summarize(manifest, root)

    def test_existing_nvlink_prediction(self):
        transfer = kernel(self.parameters).transfer
        old = replace(transfer, link="nvlink", backend="analytical_roofline_v1",
                      backend_config_sha256=None, d2d_parameters=None)
        spec = replace(kernel(self.parameters), transfer=old)
        prediction = KernelPredictionMemo().predict(spec, self.hardware, "roofline")
        self.assertAlmostEqual(prediction.t_total_s, 1000 / 200e9)


if __name__ == "__main__":
    unittest.main()
