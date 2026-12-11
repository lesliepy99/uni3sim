"""Run manifest cells and verify fixed-workload two-die sensitivity results."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from src.kernel.d2d import D2DParameters, ring_service_ns
from src.serving.deployment.integration_config import load_integration_config

ROOT = Path(__file__).resolve().parents[3]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(left, right):
    return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def inspect_result(path, expected_integration):
    data = json.loads(path.read_text())
    runtime = data["scheduler_runtime"]["main"]
    require(data["backend"] == "vllm" and runtime["effective_tensor_parallel_size"] == 2
        and runtime["platform"] == "cpu", "expected native CPU TP2 Scheduler")
    integration = data["integration"]
    require(integration["config_sha256"] == expected_integration.config_sha256
        and integration["config"] == expected_integration.manifest(), "integration receipt mismatch")
    progress = data["scheduler_progress"]["summary"]
    require(progress["request_count"] > 0
        and progress["completed_requests"] == progress["request_count"], "requests incomplete")
    series = {item["step_id"]: item for item in data["scheduler_progress"]["series"]}
    trace = {item["step_id"]: item for item in data["execution_artifact"]["schedule_trace"]["entries"]}
    computation, traffic = [], []
    total_service = 0.0
    step_services, step_durations = [], []
    dependency_count, last_end = 0, 0.0
    for step in data["execution_artifact"]["steps"]:
        predictions = {item["call_id"]: item for item in step["predictions"]}
        intervals = {item["call_id"]: item for item in step["execution_timeline"]["intervals"]}
        calls = {item["call_id"]: item for item in step["kernel_plan"]["calls"]}
        require(calls.keys() == predictions.keys() == intervals.keys(), "incomplete execution receipt")
        schedule = step["schedule_interval"]
        require(close(schedule["start_time_s"], last_end), "nonsequential baseline steps")
        duration = schedule["end_time_s"] - schedule["start_time_s"]
        require(close(duration, step["execution_timeline"]["duration_s"]), "step/makespan mismatch")
        require(close(max(item["end_time_s"] for item in intervals.values()), duration), "kernel makespan mismatch")
        for boundary in ("start_time_s", "end_time_s"):
            require(close(schedule[boundary], series[step["step_id"]][boundary])
                and close(schedule[boundary], trace[step["step_id"]][boundary]), "scheduler feedback timing mismatch")
        service = 0.0
        for call_id, call in calls.items():
            interval = intervals[call_id]
            for dependency in call["dependencies"]:
                require(intervals[dependency]["end_time_s"] <= interval["start_time_s"] + 1e-12,
                        "execution dependency violated")
                dependency_count += 1
            spec = call["kernel_spec"]
            if spec["kind"] != "COMMUNICATION":
                computation.append((call_id, spec, call["dependencies"]))
                continue
            transfer = spec["transfer"]
            require(transfer["backend"] == "analytical_d2d_v1" and transfer["link"] == "d2d"
                and transfer["participants"] == [0, 1]
                and transfer["backend_config_sha256"] == integration["config_sha256"], "wrong D2D transfer")
            parameters = D2DParameters(**transfer["d2d_parameters"])
            require(parameters == expected_integration.parameters, "D2D parameters lost in lowering")
            expected_s = ring_service_ns(transfer["operation"], transfer["bytes"], parameters) * 1e-9
            actual_s = predictions[call_id]["t_total_s"]
            require(close(actual_s, expected_s)
                and close(interval["end_time_s"] - interval["start_time_s"], expected_s), "D2D service mismatch")
            resources = interval["reserved_resource_ids"]
            require(len(resources) == 3 and any("fabric" in item for item in resources)
                and all(any(item.endswith(f":endpoint:{rank}") for item in resources) for rank in (0, 1)),
                "D2D endpoint/fabric reservation missing")
            traffic.append((step["step_id"], call_id, transfer["operation"], transfer["bytes"], transfer["participants"]))
            service += actual_s
        total_service += service
        step_services.append(service)
        step_durations.append(duration)
        last_end = schedule["end_time_s"]
    require(traffic and close(last_end, progress["end_time_s"]), "missing communication or final progress mismatch")
    requests = data["metrics"]["requests"]
    row = {"design_id": expected_integration.design_id, "integration_sha256": integration["config_sha256"],
        **integration["config"]["fabric"], "completed_requests": progress["completed_requests"],
        "steps": progress["step_count"], "communication_calls": len(traffic),
        "communication_service_sum_s": total_service, "schedule_end_s": last_end,
        "mean_ttft_s": sum(item["ttft_s"] for item in requests.values()) / len(requests),
        "mean_tpot_s": sum(item["tpot_s"] for item in requests.values()) / len(requests),
        "output_tokens_per_s": data["metrics"]["output_token_throughput_per_s"],
        "performance_timing_status": data["performance_timing_status"],
        "hardware_config_sha256": data["execution_provenance"]["hardware_configs"]["prefill"]["sha256"],
        "model_config_sha256": data["model_config_provenance"]["config_sha256"],
        "workload_hash": data["workload_hash"],
        "computation_sha256": fingerprint(computation), "traffic_sha256": fingerprint(traffic),
        "dependency_edges_checked": dependency_count}
    return row, traffic, step_services, step_durations


def summarize(manifest_path, run_dir):
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    rows, reference = [], None
    for cell in manifest["cells"]:
        cell_dir = run_dir / cell["id"]
        attempts = sorted(cell_dir.glob("attempt-[0-9][0-9][0-9][0-9]"))
        if attempts:
            cell_dir = attempts[-1]
        record = json.loads((cell_dir / "command_manifest.json").read_text())
        require(record["manifest_sha256"] == manifest_sha256, "experiment manifest changed since execution")
        require(record["plan"]["requested"] == cell["simulation"], "requested case configuration changed")
        require(record["status"] == "success" and record["returncode"] == 0
            and record["wrapper_and_simulation_entry_identities_match"] is True
            and record["request_preview_binding"] == "matched", "experiment wrapper checks failed")
        integration = load_integration_config(cell["simulation"]["integration-config"])
        row, traffic, services, durations = inspect_result(cell_dir / "result.json", integration)
        row["case_id"] = cell["id"]
        row["result_path"] = str(cell_dir / "result.json")
        if reference is None:
            reference = row, traffic, services, durations, integration.parameters
        else:
            base, base_traffic, base_services, base_durations, base_parameters = reference
            require(all(row[key] == base[key] for key in ("hardware_config_sha256", "model_config_sha256", "workload_hash")),
                    "hardware/model/workload changed across cases")
            require(row["computation_sha256"] == base["computation_sha256"], "computation changed across cases")
            require(traffic == base_traffic, "communication work changed across cases")
            expected_delta = sum((ring_service_ns(op, size, integration.parameters)
                - ring_service_ns(op, size, base_parameters)) * 1e-9 for _, _, op, size, _ in traffic)
            actual_delta = row["communication_service_sum_s"] - base["communication_service_sum_s"]
            require(close(expected_delta, actual_delta), "parameter perturbation/service delta mismatch")
            require(len(services) == len(base_services), "schedule length changed")
            # This fixed eager, synchronous workload has every collective on
            # the step critical path. Do not generalize this equality to overlap.
            require(all(close(duration - base_duration, service - base_service)
                for duration, base_duration, service, base_service
                in zip(durations, base_durations, services, base_services)), "service delta did not reach step completion")
        rows.append(row)
    require(rows, "empty sweep")
    summary = {"status": "passed", "scope": "fixed-workload two-die analytical sensitivity; not physical accuracy validation",
        "checks": ["complete native CPU TP2 requests", "matching integration parameters and digests",
            "execution dependencies and resource reservations", "per-operation ring services",
            "scheduler progress equals execution completion", "unchanged computation and traffic across cases",
            "parameter service delta equals fixed-workload step duration delta"], "cases": rows}
    (run_dir / "d2d_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (run_dir / "d2d_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    text = ["# Two-die D2D evaluation", "", summary["scope"], "",
        "All cases retain their performance_timing_status; results are mechanism checks.", "",
        "| Case | GB/s per direction | One-way ns | Comm service sum (ms) | TTFT (ms) | TPOT (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    text.extend(f"| {r['case_id']} | {r['bandwidth_bytes_per_s']/1e9:g} | {r['one_way_latency_ns']:g} | "
        f"{r['communication_service_sum_s']*1e3:.6f} | {r['mean_ttft_s']*1e3:.6f} | {r['mean_tpot_s']*1e3:.6f} |" for r in rows)
    (run_dir / "d2d_summary.md").write_text("\n".join(text) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/evaluation/experiments/eda_d2d_tp2_sweep.json"))
    parser.add_argument("--run-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if not args.summarize_only:
        command = [sys.executable, str(ROOT / "scripts/experiments/run_serving_experiments.py"),
            "--manifest", str(args.manifest), "--run-dir", str(args.run_dir),
            "--cpu-run" if args.cpu_run else "--dry-run"]
        if args.resume:
            command.append("--resume")
        subprocess.run(command, check=True)
    if not args.dry_run:
        result = summarize(args.manifest, args.run_dir)
        print(json.dumps({"status": result["status"], "cases": len(result["cases"]),
                          "summary": str(args.run_dir / "d2d_summary.md")}, indent=2))
    return 0
