"""Compatibility names for existing v1 chiplet configuration consumers.

Operator lowering lives in serving/kernel_lowering/analytical_lowering.py.
Logical work, resource mapping and prediction live in kernel/analytical/.
Identity/capability decoupling is a separate migration; the existing custom
hardware naming and v1 YAML schema remain unchanged here.
"""
from src.kernel.analytical.mapping import DENSE_BF16_V1 as MODEL, LIMITATIONS, ROLES
from src.kernel.hardware_ids import is_chiplet_id
