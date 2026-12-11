"""Closed analytical model declarations shared by validation, prediction and export.

A model is selected explicitly by KernelSpec.analytical_model. Native execution
selection is unchanged. New implementations are reviewed code, not YAML imports.
"""
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Callable

from .contracts import LogicalWork, ResourceDemand
from .dense_bf16_v1 import build_logical_work
from .mapping import DENSE_BF16_V1, LIMITATIONS, map_dense_bf16_v1


@dataclass(frozen=True)
class AnalyticalModel:
    model_id: str
    work_builder: Callable[..., LogicalWork]
    resource_mapper: Callable[[LogicalWork], ResourceDemand]

    def logical_work(self, spec):
        from src.kernel.hardware_ids import is_chiplet_id
        if (spec.analytical_model != self.model_id or not is_chiplet_id(spec.hardware_id)
                or spec.launch is not None or spec.transfer is not None
                or spec.execution_support != "unsupported" or spec.unsupported_reason != "launch_selector_unavailable"
                or spec.anonymous_l2_dirty_bytes):
            raise ValueError("analytical v1 requires its explicit unbound custom hardware contract")
        return self.work_builder(spec)

    def validate_spec(self, spec):
        self.logical_work(spec)

    def demand(self, spec):
        return self.resource_mapper(self.logical_work(spec))

    def _validate_hardware(self, spec, hardware):
        if (spec.hardware_id != hardware.hardware_id or not getattr(hardware, "roofline_only", False)
                or getattr(hardware, "chiplet_model", None) != self.model_id):
            raise ValueError("analytical model and hardware configuration disagree")

    def predict(self, spec, hardware):
        from .roofline import predict_demand
        self._validate_hardware(spec, hardware)
        return predict_demand(self.demand(spec), hardware)

    def resource_usage(self, spec, hardware):
        from .roofline import resource_usage
        self._validate_hardware(spec, hardware)
        return resource_usage(self.demand(spec), hardware, model_id=self.model_id, dtype=spec.dtype)

    def work_manifest(self, spec):
        work = self.logical_work(spec)
        demand = self.resource_mapper(work)
        return {"schema_version": 1, "logical_work": asdict(work), "resource_demand": asdict(demand),
                "limitations": list(LIMITATIONS)}


_MODELS = MappingProxyType({DENSE_BF16_V1: AnalyticalModel(DENSE_BF16_V1, build_logical_work, map_dense_bf16_v1)})


def resolve_model(model_id):
    if not isinstance(model_id, str) or model_id not in _MODELS:
        raise ValueError(f"unknown analytical model: {model_id!r}")
    return _MODELS[model_id]
