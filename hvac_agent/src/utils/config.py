"""Configuration loader for the HVAC IPR scheduling agent."""

from pathlib import Path
from typing import Any, Dict, Optional
import yaml

HVAC_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load YAML configuration and resolve relative paths against hvac_agent/."""
    path = Path(config_path) if config_path else HVAC_ROOT / "configs" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Resolve relative data & output paths so scripts work from any CWD
    for key in ("train_path", "eval_path", "test_path"):
        if key in cfg.get("data", {}):
            p = Path(cfg["data"][key])
            if not p.is_absolute():
                cfg["data"][key] = str(HVAC_ROOT / p)

    for key in ("output_dir", "figures_dir"):
        if key in cfg.get("project", {}):
            p = Path(cfg["project"][key])
            if not p.is_absolute():
                cfg["project"][key] = str(HVAC_ROOT / p)

    return cfg
