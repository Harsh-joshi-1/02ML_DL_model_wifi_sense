"""Shared YAML configuration loader with structural validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import yaml

from shared.schema import NUM_NODES, SUPPORTED_SUBCARRIER_COUNTS


def _require_keys(cfg: Mapping[str, Any], required: Iterable[str], section: str) -> None:
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"Missing required keys in '{section}': {missing}")


def load_yaml_config(config_path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file into a plain dictionary.

    Args:
        config_path: Path to YAML file.

    Returns:
        Parsed dictionary.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at root of {path}, got {type(data).__name__}.")
    return data


def validate_labeling_config(cfg: Mapping[str, Any]) -> None:
    """Validate structure and RF physical constraints of ``config_labeling.yaml``."""
    _require_keys(
        cfg,
        ("hardware", "capture", "vision", "dsp", "export"),
        section="config_labeling",
    )

    hw = cfg["hardware"]
    _require_keys(hw, ("router_mac", "nodes", "udp_pacer"), section="hardware")
    nodes = hw["nodes"]
    if not isinstance(nodes, list) or len(nodes) != NUM_NODES:
        raise ValueError(
            f"hardware.nodes must list exactly {NUM_NODES} ESP32 nodes, got {len(nodes) if isinstance(nodes, list) else type(nodes)}."
        )
    for idx, node in enumerate(nodes):
        _require_keys(node, ("node_id", "port", "baudrate", "coords_xyz"), section=f"hardware.nodes[{idx}]")
        coords = node["coords_xyz"]
        if not isinstance(coords, (list, tuple)) or len(coords) != 3:
            raise ValueError(f"hardware.nodes[{idx}].coords_xyz must have 3 floats [x, y, z].")

    dsp = cfg["dsp"]
    _require_keys(
        dsp,
        ("num_subcarriers", "imag_first", "sample_rate_hz", "bandpass", "clutter", "dfs"),
        section="dsp",
    )
    k = int(dsp["num_subcarriers"])
    if k not in SUPPORTED_SUBCARRIER_COUNTS:
        raise ValueError(
            f"dsp.num_subcarriers={k} not in supported counts {SUPPORTED_SUBCARRIER_COUNTS}."
        )

    low_hz = float(dsp["bandpass"]["low_hz"])
    high_hz = float(dsp["bandpass"]["high_hz"])
    fs_hz = float(dsp["sample_rate_hz"])
    if not (0.0 < low_hz < high_hz < 0.5 * fs_hz):
        raise ValueError(
            f"Bandpass [{low_hz}, {high_hz}] Hz must satisfy 0 < low < high < fs/2 ({0.5 * fs_hz} Hz)."
        )

    exp = cfg["export"]
    _require_keys(exp, ("window_len", "stride", "max_gap_ms", "max_pose_delta_ms"), section="export")
    if int(exp["window_len"]) <= 0 or int(exp["stride"]) <= 0:
        raise ValueError("export.window_len and export.stride must be positive integers.")


def validate_models_config(cfg: Mapping[str, Any]) -> None:
    """Validate structure of ``config_models.yaml``."""
    _require_keys(cfg, ("seed", "data", "model", "loss", "training", "tta", "evaluation"), section="config_models")
    split_mode = cfg["data"].get("split_mode", "loro")
    if split_mode not in ("temporal", "loso", "loro"):
        raise ValueError(f"Unsupported data.split_mode='{split_mode}'; expected temporal|loso|loro.")


def load_labeling_config(config_path: str | Path) -> Dict[str, Any]:
    """Load and validate ``01_data_labeling/config_labeling.yaml``."""
    cfg = load_yaml_config(config_path)
    validate_labeling_config(cfg)
    return cfg


def load_models_config(config_path: str | Path) -> Dict[str, Any]:
    """Load and validate ``02_ml_dl_models/config_models.yaml``."""
    cfg = load_yaml_config(config_path)
    validate_models_config(cfg)
    return cfg
