"""Token-local structural-compiler penalty settings."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

from verifyit.closure_compiler import FailureClass, Layer, StructuralViolation


@dataclass(frozen=True)
class ClosureCompilerConfig:
    enabled: bool = False
    markup_weight: float = 0.25
    json_weight: float = 0.25
    schema_weight: float = 0.15
    stray_weight: float = 0.10
    max_penalty: float = 1.0

    @property
    def charges_tokens(self) -> bool:
        return self.enabled and self.max_penalty > 0 and any(
            (self.markup_weight, self.json_weight, self.schema_weight, self.stray_weight)
        )

    @classmethod
    def from_section(cls, section: Mapping[str, Any]) -> "ClosureCompilerConfig":
        unknown = set(section).difference(field.name for field in fields(cls))
        if unknown:
            raise ValueError(f"unknown closure compiler settings: {sorted(unknown)}")
        config = cls(**section)
        for field in fields(config):
            value = getattr(config, field.name)
            if field.name != "enabled" and (not math.isfinite(value) or value < 0):
                raise ValueError(
                    f"closure_compiler.{field.name} must be finite and non-negative"
                )
        return config

    def weight(self, violation: StructuralViolation) -> float:
        if violation.failure_class == FailureClass.STRAY:
            return self.stray_weight
        return {
            Layer.MARKUP: self.markup_weight,
            Layer.JSON: self.json_weight,
            Layer.SCHEMA: self.schema_weight,
        }[violation.layer]
