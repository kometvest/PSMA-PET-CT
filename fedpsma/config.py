"""Config loading: a YAML file plus optional `key.sub=value` overrides from the CLI."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _coerce(value: str):
    """Parse a CLI override value with YAML rules (numbers, bools, lists)."""
    return yaml.safe_load(value)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    path = Path(path) if path else REPO_ROOT / "configs" / "default.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _coerce(raw)
    cfg["_config_path"] = str(path)
    return cfg


def resolve(cfg: dict, key: str) -> Path:
    """Resolve a `paths.<key>` entry relative to the repo root (absolute paths pass through)."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else REPO_ROOT / p


def add_config_args(parser):
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config values, e.g. --set train.epochs=10 mip.height=128")
    return parser
