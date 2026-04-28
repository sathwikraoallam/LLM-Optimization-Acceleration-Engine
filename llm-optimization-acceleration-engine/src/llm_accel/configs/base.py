from __future__ import annotations

from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict

T = TypeVar("T", bound="YAMLModel")


class YAMLModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @classmethod
    def from_yaml(cls: type[T], path: str | Path) -> T:
        p = Path(path)
        data = yaml.safe_load(p.read_text())
        if not isinstance(data, dict):
            raise ValueError(f"YAML root must be a mapping: {p}")
        return cls.model_validate(data)

    def to_yaml_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="python")

