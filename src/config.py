"""Centralised config loader. Reads config.yaml and exposes a typed accessor."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def _project_root() -> Path:
    """Return the project root (the folder containing config.yaml)."""
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "config.yaml").exists():
            return parent
    # Fallback: cwd
    return Path.cwd()


@dataclass
class Config:
    raw: dict[str, Any]
    root: Path

    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> "Config":
        root = _project_root()
        cfg_path = Path(path) if path else root / "config.yaml"
        with open(cfg_path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        return cls(raw=raw, root=root)

    # ----- typed accessors ------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, dotted: str, default: Any = None) -> Any:
        """Dotted-path getter, e.g. cfg.get('model.xgboost.max_depth')."""
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path(self, dotted: str) -> Path:
        """Resolve a config value as a path relative to the project root."""
        val = self.get(dotted)
        if val is None:
            raise KeyError(dotted)
        p = Path(val)
        return p if p.is_absolute() else (self.root / p)


_CACHED: Config | None = None


def cfg() -> Config:
    """Module-level singleton."""
    global _CACHED
    if _CACHED is None:
        _CACHED = Config.load()
    return _CACHED
