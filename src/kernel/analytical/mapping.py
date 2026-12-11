"""Versioned resource and memory policies; no operator-shape interpretation."""
from .contracts import ComputeResourceDemand, LogicalWork, MemoryDemand, ResourceDemand

DENSE_BF16_V1 = "dense_bf16_roofline_v1"
MAPPING_V1 = "dense_bf16_aggregate_resources_v1"
MEMORY_POLICY_V1 = "compulsory_dram_v1"
# V1 preserves its historical aggregate expression categories. These are not
# compiled instructions; finer exp/reciprocal mappings require a new model.
PRIMITIVE_TO_ROLE_V1 = (
    ("tensor_flop", "compute_tensor"),
    ("vector_operation", "compute_vector"),
    ("reduction_step", "compute_reduction"),
    ("fma_flop", "compute_fma"),
    ("special_function", "compute_sfu"),
    ("integer_operation", "compute_alu"),
)
ROLES = tuple(role for _, role in PRIMITIVE_TO_ROLE_V1)
LIMITATIONS = (
    "analytical_scenario_not_calibrated_hardware_prediction",
    "logical_operand_bytes_charged_to_dram_once_per_operator_no_cache_or_tile_reloads",
    "resource_engines_optimistically_overlap_within_each_operator",
    "no_launch_overhead_occupancy_wave_quantization_or_memory_queue_model",
    "D2D_endpoint_memory_and_reduction_service_not_included",
)


def map_dense_bf16_v1(work):
    if not isinstance(work, LogicalWork) or work.model_id != DENSE_BF16_V1:
        raise ValueError("v1 resource mapping requires its exact logical model")
    primitives = {item.primitive: item.count for item in work.operations}
    if set(primitives) - {primitive for primitive, _ in PRIMITIVE_TO_ROLE_V1}:
        raise ValueError("v1 resource mapping has no binding for this mathematical primitive")
    return ResourceDemand(MAPPING_V1, MEMORY_POLICY_V1,
        tuple(ComputeResourceDemand(role, primitives.get(primitive, 0)) for primitive, role in PRIMITIVE_TO_ROLE_V1),
        (MemoryDemand("dram", work.read_bytes, work.write_bytes),))
