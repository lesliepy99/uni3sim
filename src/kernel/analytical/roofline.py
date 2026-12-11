"""Time prediction and reporting consume the same untimed resource demand."""
import math

from .mapping import LIMITATIONS, ROLES


def predict_demand(demand, hardware):
    from src.kernel.predictors.common import prediction_from_ns, roofline_ns
    if len(demand.memory) != 1 or demand.memory[0].role != "dram":
        raise NotImplementedError("aggregate Roofline currently prices one DRAM memory level")
    memory, = demand.memory
    duration_ns = roofline_ns(demand.compute_by_role, hardware, memory.read_bytes + memory.write_bytes)
    if not math.isfinite(duration_ns):
        raise ValueError("analytical service must be finite")
    # Preserve the historical v1 prediction label and service values.
    return prediction_from_ns(duration_ns, "analytical_chiplet_roofline")


def resource_usage(demand, hardware, *, model_id, dtype):
    counts = demand.compute_by_role
    memory, = demand.memory
    traffic = {"availability": "available", "read_bytes": memory.read_bytes,
        "write_bytes": memory.write_bytes, "capacity_bytes_per_s": hardware.resource_by_role("dram").capacity,
        "basis": "analytical logical operands charged once to DRAM per operator", "source": model_id,
        "limitations": list(LIMITATIONS)}
    tensor = {"availability": "available", "operations_by_role": {"compute_tensor": counts["compute_tensor"]},
        "issued_operations_by_role": None, "basis": model_id, "work_scope": "useful_mathematical_tensor_operations"}
    return {"availability": "available", "dtype": dtype, "compute": [
        {"role": role, "operations": counts[role], "capacity_operations_per_s": hardware.resource_by_role(role).capacity}
        for role in ROLES if counts[role]], "tensor_work": tensor,
        "memory_traffic": {"hbm": traffic, "l2": {"availability": "unavailable", "reason": "chiplet model has no cache"}},
        "logical_bytes": memory.read_bytes + memory.write_bytes,
        "hbm_capacity_bytes_per_s": hardware.resource_by_role("dram").capacity,
        "l2_traffic": {"availability": "unavailable", "reason": "chiplet model has no cache"},
        "source": model_id, "limitations": list(LIMITATIONS)}
