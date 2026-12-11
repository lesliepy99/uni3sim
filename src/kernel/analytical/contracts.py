"""Immutable untimed logical work and mapped resource demand.

Logical work describes mathematical expressions and operand payloads. Mapping
policies choose the hardware roles and memory levels; neither owns a schedule.
"""
from dataclasses import dataclass


def nonnegative_integer(name, value):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True)
class OperationCount:
    primitive: str
    count: int

    def __post_init__(self):
        if not isinstance(self.primitive, str) or not self.primitive:
            raise ValueError("operation primitive must be named")
        nonnegative_integer("operation count", self.count)


@dataclass(frozen=True)
class OperandPayload:
    name: str
    dtype: str
    read_bytes: int = 0
    write_bytes: int = 0

    def __post_init__(self):
        widths = {"bf16": 2, "fp32": 4, "int32": 4, "int64": 8, "bool": 1}
        if not isinstance(self.name, str) or not self.name or self.dtype not in widths:
            raise ValueError("operand requires a name and a supported explicit dtype")
        for name in ("read_bytes", "write_bytes"):
            value = getattr(self, name)
            nonnegative_integer(name, value)
            if value % widths[self.dtype]:
                raise ValueError("operand payload must contain whole typed elements")


@dataclass(frozen=True)
class LogicalWork:
    model_id: str
    operations: tuple[OperationCount, ...]
    operands: tuple[OperandPayload, ...]

    def __post_init__(self):
        if not isinstance(self.model_id, str) or not self.model_id:
            raise ValueError("logical work requires a versioned model identity")
        for field, expected, name in ((self.operations, OperationCount, "primitive"),
                                      (self.operands, OperandPayload, "name")):
            if not isinstance(field, tuple) or any(not isinstance(item, expected) for item in field):
                raise TypeError("logical work requires immutable typed tuples")
            if len({getattr(item, name) for item in field}) != len(field):
                raise ValueError("logical work entries must have unique identities")
        if self.read_bytes + self.write_bytes <= 0:
            raise ValueError("logical work requires a nonempty operand payload")

    @property
    def read_bytes(self):
        return sum(operand.read_bytes for operand in self.operands)

    @property
    def write_bytes(self):
        return sum(operand.write_bytes for operand in self.operands)


@dataclass(frozen=True)
class ComputeResourceDemand:
    role: str
    operations: int

    def __post_init__(self):
        if not isinstance(self.role, str) or not self.role:
            raise ValueError("compute demand requires a resource role")
        nonnegative_integer("resource operations", self.operations)


@dataclass(frozen=True)
class MemoryDemand:
    role: str
    read_bytes: int
    write_bytes: int

    def __post_init__(self):
        if not isinstance(self.role, str) or not self.role:
            raise ValueError("memory demand requires a resource role")
        nonnegative_integer("memory read bytes", self.read_bytes)
        nonnegative_integer("memory write bytes", self.write_bytes)


@dataclass(frozen=True)
class ResourceDemand:
    mapping_id: str
    memory_policy_id: str
    compute: tuple[ComputeResourceDemand, ...]
    memory: tuple[MemoryDemand, ...]

    def __post_init__(self):
        if not all(isinstance(value, str) and value for value in (self.mapping_id, self.memory_policy_id)):
            raise ValueError("resource demand requires versioned mapping and memory policy identities")
        for entries, expected, name in ((self.compute, ComputeResourceDemand, "role"),
                                         (self.memory, MemoryDemand, "role")):
            if not isinstance(entries, tuple) or any(not isinstance(item, expected) for item in entries):
                raise TypeError("resource demand requires immutable typed tuples")
            if len({getattr(item, name) for item in entries}) != len(entries):
                raise ValueError("resource demand entries must have unique roles")

    @property
    def compute_by_role(self):
        return {item.role: item.operations for item in self.compute}
