"""Configuration loading and result-path helpers."""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path, quick: bool = False) -> dict[str, Any]:
    """Load a YAML config. With ``quick``, apply its ``quick:`` overrides and write to results/_quick/."""
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    overrides = cfg.pop("quick", None) or {}
    if quick:
        cfg.update(overrides)
        cfg["output_dir"] = f"results/_quick/{Path(cfg['output_dir']).name}"
    cfg["_config_path"] = str(path)
    return cfg


def results_dir(cfg: dict, default: str) -> Path:
    out = Path(cfg.get("output_dir", default))
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    return out


class _NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def _clean_nan(obj):
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {k: _clean_nan(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_nan(v) for v in obj]
    return obj


def write_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_clean_nan(json.loads(json.dumps(obj, cls=_NpEncoder))), indent=2)
    path.write_text(text + "\n", encoding="utf-8")


def run_metadata(cfg: dict, seconds: float) -> dict:
    import networkx
    import pandas
    import scipy
    import sklearn

    return {
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "config_path": os.path.relpath(cfg.get("_config_path", ""), ROOT) if cfg.get("_config_path") else None,
        "runtime_seconds": round(seconds, 1),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pandas.__version__,
        "scikit_learn": sklearn.__version__,
        "networkx": networkx.__version__,
    }
