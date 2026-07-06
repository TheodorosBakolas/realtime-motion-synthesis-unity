"""YAML configuration loading for training runs."""
from __future__ import annotations

import copy
import os
from typing import Any

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - exercised in minimal envs
    # NOTE: PyYAML is optional; when it is missing we fall back to the tiny hand-rolled
    # parser below so that training can still read its config, instead of hard-failing
    # on machines where only the standard library is available.
    yaml = None


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(BASE_DIR, "config", "default.yaml")

VERSION_PRESETS = {
    # The deployed training schedule for the lstm_attn_pca model
    # (full-sequence Phase 2), merged over default.yaml.
    "lstm_attn_pca": os.path.join(BASE_DIR, "config", "lstm_attn_pca.yaml"),
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return ``base`` recursively merged with ``override``."""
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _strip_comment(line: str) -> str:
    in_single = False
    in_double = False
    for index, char in enumerate(line):
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif char == "#" and not in_single and not in_double:
            return line[:index]
    return line


def _split_inline_list(value: str) -> list[str]:
    items = []
    current = []
    in_single = False
    in_double = False
    for char in value:
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif char == "," and not in_single and not in_double:
            items.append("".join(current).strip())
            current = []
            continue
        current.append(char)
    if current:
        items.append("".join(current).strip())
    return items


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if value in {"", "null", "Null", "NULL", "~"}:
        return None
    if value in {"true", "True", "TRUE"}:
        return True
    if value in {"false", "False", "FALSE"}:
        return False
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in _split_inline_list(inner)]
    try:
        if any(marker in value for marker in (".", "e", "E")):
            return float(value)
        return int(value)
    except ValueError:
        return value


def _prepare_yaml_lines(text: str) -> list[tuple[int, str]]:
    prepared = []
    for raw_line in text.splitlines():
        stripped = _strip_comment(raw_line).rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        prepared.append((indent, stripped.strip()))
    return prepared


def _parse_key_value(content: str) -> tuple[str, str]:
    key, sep, value = content.partition(":")
    if not sep:
        raise ValueError(f"Expected key/value YAML entry, got: {content}")
    return key.strip(), value.strip()


def _parse_block(lines: list[tuple[int, str]], index: int, indent: int):
    if index >= len(lines):
        return {}, index
    if lines[index][1].startswith("- "):
        return _parse_list(lines, index, indent)
    return _parse_map(lines, index, indent)


def _parse_map(lines: list[tuple[int, str]], index: int, indent: int):
    result = {}
    while index < len(lines):
        line_indent, content = lines[index]
        if line_indent < indent:
            break
        if line_indent > indent:
            raise ValueError(f"Unexpected indentation near: {content}")
        if content.startswith("- "):
            break

        key, value = _parse_key_value(content)
        index += 1
        if value:
            result[key] = _parse_scalar(value)
        elif index < len(lines) and lines[index][0] > line_indent:
            result[key], index = _parse_block(lines, index, lines[index][0])
        else:
            result[key] = {}
    return result, index


def _parse_list(lines: list[tuple[int, str]], index: int, indent: int):
    result = []
    while index < len(lines):
        line_indent, content = lines[index]
        if line_indent < indent:
            break
        if line_indent != indent or not content.startswith("- "):
            break

        item_text = content[2:].strip()
        index += 1
        if not item_text:
            if index < len(lines) and lines[index][0] > line_indent:
                item, index = _parse_block(lines, index, lines[index][0])
            else:
                item = None
        elif ":" in item_text:
            key, value = _parse_key_value(item_text)
            item = {key: _parse_scalar(value) if value else {}}
            while index < len(lines) and lines[index][0] > line_indent:
                extra, index = _parse_block(lines, index, lines[index][0])
                if isinstance(extra, dict):
                    item.update(extra)
                else:
                    raise ValueError(f"Unexpected nested list item near: {item_text}")
        else:
            item = _parse_scalar(item_text)
        result.append(item)
    return result, index


def _simple_yaml_load(text: str) -> dict[str, Any]:
    lines = _prepare_yaml_lines(text)
    if not lines:
        return {}
    parsed, index = _parse_block(lines, 0, lines[0][0])
    if index != len(lines):
        raise ValueError("Could not parse full YAML document")
    if not isinstance(parsed, dict):
        raise ValueError("Top-level YAML document must be a mapping")
    return parsed


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        if yaml is not None:
            return yaml.safe_load(handle) or {}
        return _simple_yaml_load(handle.read())


def _resolve_config_path(config_path: str) -> str:
    if os.path.isabs(config_path):
        return config_path
    return os.path.join(BASE_DIR, config_path)


def load_config(version: str | None = None, config_path: str | None = None) -> dict[str, Any]:
    """Load default config, optionally merged with a version or custom config.

    Precedence is ``default.yaml`` -> version preset -> custom config.
    Passing only ``default.yaml`` keeps the base deployed behavior.
    """
    config = _load_yaml(DEFAULT_CONFIG)

    normalized_version = version.lower() if version else None
    if normalized_version:
        if normalized_version not in VERSION_PRESETS:
            available = ", ".join(sorted(VERSION_PRESETS))
            raise ValueError(f"Unknown version '{version}'. Available: {available}")
        config = _deep_merge(config, _load_yaml(VERSION_PRESETS[normalized_version]))

    resolved_custom = None
    if config_path:
        resolved_custom = _resolve_config_path(config_path)
        config = _deep_merge(config, _load_yaml(resolved_custom))

    config["_meta"] = {
        "version": normalized_version or "default",
        "config_path": resolved_custom,
    }
    return config


def _get_nested(mapping: dict[str, Any], *keys: str, default=None):
    current = mapping
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def flatten_for_trainer(cfg: dict[str, Any], action_name: str | None = None) -> dict[str, Any]:
    """Convert nested YAML config into the flat dict used by trainer.py."""
    arch = cfg.get("architecture", {})
    encoder = arch.get("encoder", {})
    first_pose = arch.get("first_pose_encoder", {})
    decoder = arch.get("decoder", {})
    conditioning = arch.get("conditioning", {})

    training = cfg.get("training", {})
    phase1 = training.get("phase1", {})
    phase2 = training.get("phase2", {})
    augmentation = training.get("augmentation", {})
    gpu = training.get("gpu", {})
    paths = cfg.get("paths", {})
    meta = cfg.get("_meta", {})

    if isinstance(conditioning, dict):
        category_size = conditioning.get("category_size", 4)
    else:
        category_size = 4

    flat = {
        "version": meta.get("version", "default"),
        "config_path": meta.get("config_path"),
        "hidden_size": encoder.get("hidden_size", 40),
        "num_layers": encoder.get("num_layers", 2),
        "encoder_dropout": encoder.get("dropout", 0.05),
        "proj_dim": first_pose.get("proj_dim", 128),
        "first_pose_dropout": first_pose.get("dropout", 0.1),
        "fc_hidden": decoder.get("fc_hidden", 128),
        "category_size": category_size,
        "geometry_in_gradient": training.get("geometry_in_gradient", True),
        "use_early_stopping": training.get("use_early_stopping", True),
        "use_scheduler": training.get("use_scheduler", True),
        "warmup_epochs": phase1.get("max_epochs", 3000),
        "phase1_lr": phase1.get("lr", 1e-3),
        "phase1_weight_decay": phase1.get("weight_decay", 1e-4),
        "warmup_patience": phase1.get("patience", 500),
        "warmup_target_distper": phase1.get("target_distper", 1.0),
        "warmup_target_min_epoch": phase1.get("target_distper_min_epoch", 200),
        "warmup_scheduler_patience": phase1.get("scheduler_patience", 200),
        "warmup_scheduler_factor": phase1.get("scheduler_factor", 0.5),
        "warmup_min_lr": phase1.get("min_lr", 1e-6),
        "phase1_mse_weight": phase1.get("mse_weight", 1.0),
        "phase1_vol_weight": phase1.get("vol_weight", 0.0),
        "phase1_curv_weight": phase1.get("curv_weight", 0.0),
        "phase1_edge_weight": phase1.get("edge_weight", 0.0),
        "skip_phase2": not phase2.get("enabled", True),
        "num_epochs": phase2.get("max_epochs", 5000),
        "phase2_lr": phase2.get("lr", 1e-4),
        "phase2_weight_decay": phase2.get("weight_decay", 1e-4),
        "patience": phase2.get("patience", 500),
        "scheduler_patience": phase2.get("scheduler_patience", 150),
        "scheduler_factor": phase2.get("scheduler_factor", 0.5),
        "min_lr": phase2.get("min_lr", 1e-6),
        "phase2_vol_weight": phase2.get("vol_weight", 0.01),
        "phase2_curv_weight": phase2.get("curv_weight", 0.01),
        "phase2_edge_weight": phase2.get("edge_weight", 0.02),
        "geom_ramp_epochs": phase2.get("geom_ramp_epochs", 300),
        "fs_eval_interval": phase2.get("fs_eval_interval", 5),
        "distper_tolerance": phase2.get("distper_tolerance", 1.5),
        "use_speed_augmentation": augmentation.get("slerp_speed_variants", True),
        "speed_factors": augmentation.get("speed_factors", [0.8, 1.2]),
        "bone_noise_sigma": augmentation.get("bone_noise_sigma", 0.01),
        "use_amp": gpu.get("amp", True),
        "use_torch_compile": gpu.get("torch_compile", True),
        "use_tf32": gpu.get("tf32", False),
        "pin_memory": gpu.get("pin_memory", True),
        "num_workers": gpu.get("num_workers", 2),
        "grad_clip_max_norm": gpu.get("grad_clip_max_norm", 50.0),
        "train_ratio": training.get("train_ratio", 0.8),
        "seed": training.get("seed", 42),
        "pca_basis_dir": paths.get("pca_basis", "pca_basis"),
        "training_history_dir": paths.get("training_history", "training_history"),
        "training_history_file": paths.get("training_history_file", "training_history.jsonl"),
        "loss_plots_dir": paths.get("loss_plots", "losses"),
    }

    flat["weight_decay"] = flat["phase2_weight_decay"]

    if action_name:
        action_cfg = cfg.get("per_action", {}).get(action_name, {})
        for source, dest in [
            ("max_epochs", "warmup_epochs"),
            ("lr", "phase1_lr"),
            ("weight_decay", "phase1_weight_decay"),
            ("patience", "warmup_patience"),
            ("target_distper", "warmup_target_distper"),
            ("target_distper_min_epoch", "warmup_target_min_epoch"),
            ("scheduler_patience", "warmup_scheduler_patience"),
            ("scheduler_factor", "warmup_scheduler_factor"),
            ("min_lr", "warmup_min_lr"),
            ("mse_weight", "phase1_mse_weight"),
            ("vol_weight", "phase1_vol_weight"),
            ("curv_weight", "phase1_curv_weight"),
            ("edge_weight", "phase1_edge_weight"),
        ]:
            value = _get_nested(action_cfg, "phase1", source)
            if value is not None:
                flat[dest] = value

        for source, dest in [
            ("enabled", "phase2_enabled"),
            ("max_epochs", "num_epochs"),
            ("lr", "phase2_lr"),
            ("weight_decay", "phase2_weight_decay"),
            ("patience", "patience"),
            ("scheduler_patience", "scheduler_patience"),
            ("scheduler_factor", "scheduler_factor"),
            ("min_lr", "min_lr"),
            ("vol_weight", "phase2_vol_weight"),
            ("curv_weight", "phase2_curv_weight"),
            ("edge_weight", "phase2_edge_weight"),
            ("geom_ramp_epochs", "geom_ramp_epochs"),
            ("fs_eval_interval", "fs_eval_interval"),
            ("distper_tolerance", "distper_tolerance"),
        ]:
            value = _get_nested(action_cfg, "phase2", source)
            if value is not None:
                if dest == "phase2_enabled":
                    flat["skip_phase2"] = not value
                else:
                    flat[dest] = value

        if "category_size" in action_cfg:
            flat["category_size"] = action_cfg["category_size"]

    flat["weight_decay"] = flat["phase2_weight_decay"]
    return flat