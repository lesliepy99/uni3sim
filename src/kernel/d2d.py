"""Explicit error-free two-die link parameters; no hardware-name presets."""

from dataclasses import dataclass
import math


D2D_BACKEND = "analytical_d2d_v1"


@dataclass(frozen=True)
class D2DParameters:
    """Effective payload bandwidth per direction and fixed serial latencies.

    Protocol encoding efficiency is already included in bandwidth. Startup is
    charged once per operation; propagation is charged per dependent round.
    Local reduction, endpoint memory service and packet mechanisms are outside
    this first model. The timeline owns aggregate call contention.
    """

    bandwidth_bytes_per_s: float
    one_way_latency_ns: float
    startup_latency_ns: float

    def __post_init__(self):
        for name in ("bandwidth_bytes_per_s", "one_way_latency_ns", "startup_latency_ns"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0
                    or name == "bandwidth_bytes_per_s" and value == 0):
                raise ValueError(f"invalid D2D {name}: {value!r}")
            object.__setattr__(self, name, float(value))


def validate_d2d_contract(contract):
    """Keep D2D parameters exclusive to their complete declared contract."""
    parameters = contract.d2d_parameters
    if contract.backend != D2D_BACKEND:
        if parameters is not None or contract.link == "d2d":
            raise ValueError("D2D parameters/link require analytical_d2d_v1")
        return
    if (not isinstance(parameters, D2DParameters) or contract.link != "d2d"
            or contract.algorithm != "ring" or contract.topology != "ring"
            or contract.operation not in ("all_reduce", "all_gather")
            or contract.backend_config_sha256 is None):
        raise ValueError("D2D requires explicit parameters, config digest and ring all_reduce/all_gather")
    if hasattr(contract, "participants"):
        if (contract.participants != (0, 1) or contract.direction != "collective"
                or contract.bytes_semantics != "per_rank_input"
                or contract.implementation is not None or contract.participant_nic_ids
                or contract.partition_bytes or contract.traffic_matrix_bytes):
            raise ValueError("D2D v1 requires ranks (0, 1) and an ordinary per-rank collective")


def ring_service_ns(operation, payload_bytes, parameters):
    """Two ranks: AR sends S bytes in two rounds; AG sends S in one round."""
    if operation not in ("all_reduce", "all_gather"):
        raise ValueError("D2D v1 supports only all_reduce and all_gather")
    if type(payload_bytes) is not int or payload_bytes <= 0:
        raise ValueError("D2D payload must be positive integer bytes")
    if not isinstance(parameters, D2DParameters):
        raise TypeError("D2D requires D2DParameters")
    rounds = 2 if operation == "all_reduce" else 1
    duration_ns = (payload_bytes / parameters.bandwidth_bytes_per_s * 1e9
            + rounds * parameters.one_way_latency_ns + parameters.startup_latency_ns)
    if not math.isfinite(duration_ns):
        raise ValueError("D2D service exceeds the finite model range")
    return duration_ns
