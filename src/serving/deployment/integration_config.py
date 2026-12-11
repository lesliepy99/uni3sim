"""Versioned physical integration input, initially one two-die package."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re

from src.kernel.d2d import D2DParameters


def _exact(value, fields, label):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError(f"{label} requires exactly {sorted(fields)}")


def _identifier(value):
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_.-]+", value) is None:
        raise ValueError("integration identities must use letters, digits, _, . or -")
    return value


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate integration key: {key}")
        result[key] = value
    return result


@dataclass(frozen=True)
class TwoDieIntegration:
    design_id: str
    chiplets: tuple[tuple[str, int], ...]
    parameters: D2DParameters
    source_kind: str
    description: str

    @property
    def config_sha256(self):
        encoded = json.dumps(self.manifest(), sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def manifest(self):
        return {"schema_version": 1, "design_id": self.design_id,
            "chiplets": [{"die_id": name, "rank": rank} for name, rank in self.chiplets],
            "fabric": {"kind": "two_die_full_duplex", **asdict(self.parameters)},
            "provenance": {"source_kind": self.source_kind, "description": self.description}}


def load_integration_config(path):
    config = json.loads(Path(path).read_text(), object_pairs_hook=_unique_object)
    _exact(config, ("schema_version", "design_id", "chiplets", "fabric", "provenance"), "integration")
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("integration schema_version must be 1")
    design_id = _identifier(config["design_id"])
    chiplets = config["chiplets"]
    if not isinstance(chiplets, list) or len(chiplets) != 2:
        raise ValueError("integration v1 requires exactly two compute chiplets")
    mappings = []
    for item in chiplets:
        _exact(item, ("die_id", "rank"), "chiplet")
        if type(item["rank"]) is not int:
            raise ValueError("chiplet rank must be an integer")
        mappings.append((_identifier(item["die_id"]), item["rank"]))
    if len({name for name, _ in mappings}) != 2 or {rank for _, rank in mappings} != {0, 1}:
        raise ValueError("integration requires unique die IDs mapped once to ranks 0 and 1")
    fabric = config["fabric"]
    _exact(fabric, ("kind", "bandwidth_bytes_per_s", "one_way_latency_ns", "startup_latency_ns"), "fabric")
    if fabric["kind"] != "two_die_full_duplex":
        raise ValueError("integration v1 supports only two_die_full_duplex")
    parameters = D2DParameters(**{name: value for name, value in fabric.items() if name != "kind"})
    provenance = config["provenance"]
    _exact(provenance, ("source_kind", "description"), "provenance")
    if provenance["source_kind"] not in ("analytical_scenario", "public_reference", "eda_derived", "measured"):
        raise ValueError("unknown integration parameter source_kind")
    if not isinstance(provenance["description"], str) or not provenance["description"].strip():
        raise ValueError("integration requires a non-empty provenance description")
    return TwoDieIntegration(design_id, tuple(sorted(mappings, key=lambda item: item[1])),
                             parameters, provenance["source_kind"], provenance["description"])
