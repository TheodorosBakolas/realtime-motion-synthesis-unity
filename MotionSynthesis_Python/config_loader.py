"""YAML configuration loading for training runs."""
from __future__ import annotations

import copy
import os
from typing import Any

import yaml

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


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _resolve_config_path(config_path: str) -> str:
    if os.path.isabs(config_path):
        return config_path
    return os.path.join(BASE_DIR, config_path)


def _unknown_settings(custom: dict[str, Any], known: dict[str, Any], place: str = "") -> list[str]:
    """Settings that mean nothing here, for example because of a typing mistake."""
    unknown = []
    for key, value in custom.items():
        if key not in known:
            unknown.append(place + key)
        elif isinstance(value, dict) and isinstance(known[key], dict):
            unknown += _unknown_settings(value, known[key], f"{place}{key}.")
    return unknown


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
        custom = _load_yaml(resolved_custom)
        # Under per_action, every action takes the same settings as "training".
        action_settings = {**config["training"], "category_size": None}
        actions = dict.fromkeys(custom.get("per_action", {}), action_settings)
        unknown = _unknown_settings(custom, {**config, "per_action": actions})
        if unknown:
            raise ValueError(f"Unknown settings in {resolved_custom}: {', '.join(unknown)}")
        config = _deep_merge(config, custom)

    config["_meta"] = {
        "version": normalized_version or "default",
        "config_path": resolved_custom,
    }
    return config


# Setting used by the training code -> its place in the YAML files.
_SETTINGS = {
    "hidden_size": "architecture.encoder.hidden_size",
    "num_layers": "architecture.encoder.num_layers",
    "encoder_dropout": "architecture.encoder.dropout",
    "proj_dim": "architecture.first_pose_encoder.proj_dim",
    "first_pose_dropout": "architecture.first_pose_encoder.dropout",
    "fc_hidden": "architecture.decoder.fc_hidden",
    "category_size": "architecture.conditioning.category_size",
    "seed": "training.seed",
    "geometry_in_gradient": "training.geometry_in_gradient",
    "use_early_stopping": "training.use_early_stopping",
    "use_scheduler": "training.use_scheduler",
    "warmup_epochs": "training.phase1.max_epochs",
    "phase1_lr": "training.phase1.lr",
    "phase1_weight_decay": "training.phase1.weight_decay",
    "warmup_patience": "training.phase1.patience",
    "warmup_target_distper": "training.phase1.target_distper",
    "warmup_target_min_epoch": "training.phase1.target_distper_min_epoch",
    "warmup_scheduler_patience": "training.phase1.scheduler_patience",
    "warmup_scheduler_factor": "training.phase1.scheduler_factor",
    "warmup_min_lr": "training.phase1.min_lr",
    "phase1_mse_weight": "training.phase1.mse_weight",
    "phase1_vol_weight": "training.phase1.vol_weight",
    "phase1_curv_weight": "training.phase1.curv_weight",
    "phase1_edge_weight": "training.phase1.edge_weight",
    "num_epochs": "training.phase2.max_epochs",
    "phase2_lr": "training.phase2.lr",
    "phase2_weight_decay": "training.phase2.weight_decay",
    "patience": "training.phase2.patience",
    "scheduler_patience": "training.phase2.scheduler_patience",
    "scheduler_factor": "training.phase2.scheduler_factor",
    "min_lr": "training.phase2.min_lr",
    "phase2_vol_weight": "training.phase2.vol_weight",
    "phase2_curv_weight": "training.phase2.curv_weight",
    "phase2_edge_weight": "training.phase2.edge_weight",
    "geom_ramp_epochs": "training.phase2.geom_ramp_epochs",
    "fs_eval_interval": "training.phase2.fs_eval_interval",
    "distper_tolerance": "training.phase2.distper_tolerance",
    "use_speed_augmentation": "training.augmentation.slerp_speed_variants",
    "speed_factors": "training.augmentation.speed_factors",
    "bone_noise_sigma": "training.augmentation.bone_noise_sigma",
    "use_amp": "training.gpu.amp",
    "use_torch_compile": "training.gpu.torch_compile",
    "use_tf32": "training.gpu.tf32",
    "grad_clip_max_norm": "training.gpu.grad_clip_max_norm",
    "pca_basis_dir": "paths.pca_basis",
    "training_history_dir": "paths.training_history",
    "training_history_file": "paths.training_history_file",
    "loss_plots_dir": "paths.loss_plots",
}


def _get_nested(mapping: dict[str, Any], path: str) -> Any:
    for key in path.split("."):
        mapping = mapping[key]
    return mapping


def flatten_for_trainer(cfg: dict[str, Any], action_name: str | None = None) -> dict[str, Any]:
    """The settings for training one action, as one flat dict.

    ``per_action`` in the YAML files overrides the general phase settings.
    """
    action_cfg = cfg.get("per_action", {}).get(action_name, {})
    phases = {phase: action_cfg[phase] for phase in ("phase1", "phase2") if phase in action_cfg}
    merged = _deep_merge(cfg, {"training": phases})

    flat = {name: _get_nested(merged, path) for name, path in _SETTINGS.items()}
    flat["version"] = cfg["_meta"]["version"]
    flat["config_path"] = cfg["_meta"]["config_path"]
    flat["skip_phase2"] = not merged["training"]["phase2"]["enabled"]
    flat["category_size"] = action_cfg.get("category_size", flat["category_size"])
    return flat
