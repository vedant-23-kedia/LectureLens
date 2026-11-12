"""Loading config.yaml and the .env secrets.

Config is read once and handed around as a Config object. Access is by dotted
path (`cfg.get("keyframes.ssim_threshold")`) so modules do not have to know how
the YAML is nested, and a missing key fails loudly rather than silently
defaulting.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

_MISSING = object()


@dataclass
class Config:
    data: dict
    path: Path

    def get(self, dotted: str, default: Any = _MISSING) -> Any:
        """Look up `a.b.c`. Raises KeyError if absent and no default given."""
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                if default is _MISSING:
                    raise KeyError(f"{dotted!r} not found in {self.path.name}")
                return default
            node = node[part]
        return node

    def section(self, name: str) -> dict:
        """A whole top-level block, e.g. cfg.section('keyframes')."""
        value = self.get(name)
        if not isinstance(value, dict):
            raise TypeError(f"{name!r} is not a config section")
        return value

    def resolve_path(self, dotted: str) -> Path:
        """A path from the `paths` block, made absolute and created if needed."""
        p = PROJECT_ROOT / str(self.get(dotted))
        p.mkdir(parents=True, exist_ok=True)
        return p

    def __contains__(self, dotted: str) -> bool:
        return self.get(dotted, None) is not None


def load_config(path: str | Path | None = None) -> Config:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return Config(data=data, path=config_path)


def load_env(path: str | Path | None = None) -> None:
    """Load .env into os.environ without overwriting real environment vars.

    Uses python-dotenv when available and falls back to a minimal parser so a
    fresh checkout works before dependencies are installed.
    """
    env_path = Path(path) if path else PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def get_api_key(name: str, required: bool = False) -> str | None:
    """Read a secret from the environment. Never read keys from config.yaml."""
    value = os.environ.get(name)
    if required and not value:
        raise RuntimeError(
            f"{name} is not set. Copy .env.example to .env and fill it in."
        )
    return value


def resolve_device(requested: str = "auto") -> str:
    """Turn runtime.device into a concrete device string.

    Falls back to CPU whenever torch is absent or no GPU is visible, since GPU
    is optional throughout the project.
    """
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
