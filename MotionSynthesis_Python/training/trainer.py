"""Training & evaluation loops and two-phase orchestration.

All functions take the model as an argument rather than being methods.
"""
from __future__ import annotations

import math
import os
import time
import datetime
import json
import subprocess

import torch
import torch.nn as nn

from training.losses import (
    compute_volume_loss_sequence,
    curvature_loss_sequence,
    compute_edge_length_loss_sequence,
)
from training.metrics import DistancePercentageGlobal, DistancePercentagePerFrameMean
from training.augmentation import inject_bone_noise
from training.logger import TrainingLogger


# Helper: gradient / parameter check

def _sd_module(model):
    """Return the module to use for state_dict save/load.

    ``torch.compile`` wraps the model and prefixes every state_dict key with
    ``_orig_mod.``. The compiled wrapper and the original module share the same
    parameter tensors, so using the unwrapped module yields clean (unprefixed)
    keys with identical values - checkpoints stay loadable by the normal
    (eager) model path. Returns ``model`` unchanged when not compiled.
    """
    return getattr(model, "_orig_mod", model)


def check_params(model, device):
    """Verify all parameters are on *device* and float32. Raises on mismatch."""
    wrong = False
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.device.type != ('cuda' if 'cuda' in str(device) else 'cpu'):
            print(f"[WARN] Param on wrong device: {name} @ {p.device}")
            wrong = True
        if p.dtype != torch.float32:
            print(f"[WARN] Param dtype != float32: {name} @ {p.dtype}")
            wrong = True
    if wrong:
        raise RuntimeError("Parameter device/dtype mismatch. Fix before training.")


def _clip_or_measure_grad_norm(parameters, max_norm):
    params = [p for p in parameters if p.grad is not None]
    if not params:
        return 0.0
    if max_norm is not None:
        grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm)
        return grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm
    total_sq = 0.0
    for param in params:
        param_norm = param.grad.detach().data.norm(2).item()
        total_sq += param_norm * param_norm
    return math.sqrt(total_sq)


# Single-epoch training loop

def train_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
    *,
    # Per-action geometry (used when geometry_per_action is None)
    faces_tensor=None,
    rest_pose_tensor=None,
    L=None,
    num_vertices=None,
    initial_volume=None,
    edges=None,
    rest_edge_lengths=None,
    # Categories geometry
    geometry_per_action=None,
    # Loss weights
    mse_weight=1.0,
    vol_weight=0.0,
    curv_weight=0.0,
    edge_weight=0.0,
    # Training options
    bone_noise_sigma=0.0,
    scaler=None,
    grad_clip_norm=50.0,
    geometry_in_gradient=True,
):
    """Run one training epoch over *train_loader*.

    Handles both per-action and categories modes:
    - If ``geometry_per_action`` is provided -> categories mode (DataLoader
      yields ``(bones, first_frame, target, avg, category, action_name)``).
    - Otherwise -> per-action mode (DataLoader yields
      ``(bones, first_frame, target, avg)``).

    Returns a dict of averaged metrics over batches.
    """
    model.train()
    use_amp = scaler is not None and "cuda" in str(device)
    is_categories = geometry_per_action is not None

    mse_sum = torch.tensor(0.0, device=device)
    # DistPer is logging-only; accumulate on-GPU and sync once per epoch (avoids
    # a GPU->CPU stall on every sample/step, which dominates for this small model).
    dpg_sum = torch.tensor(0.0, device=device)
    dpf_sum = torch.tensor(0.0, device=device)
    vol_sum = torch.tensor(0.0, device=device)
    curv_sum = torch.tensor(0.0, device=device)
    edge_sum = torch.tensor(0.0, device=device)
    total_sum = torch.tensor(0.0, device=device)
    grad_norm_sum = 0.0
    per_action_mse = {}
    last_predicted = None

    for batch in train_loader:
        #  Unpack batch
        if is_categories:
            bone_matrices, first_frame, target_mesh, mesh_avg, category_vector, action_name = batch
            category_vector = category_vector.to(device, non_blocking=True)
            action = action_name[0]
            f_t, rp_t, n_v, iv, l_mat, edg, rel = geometry_per_action[action]
        else:
            bone_matrices, first_frame, target_mesh, mesh_avg = batch
            f_t, rp_t, n_v, iv = faces_tensor, rest_pose_tensor, num_vertices, initial_volume
            l_mat, edg, rel = L, edges, rest_edge_lengths

        bone_matrices = bone_matrices.to(device, non_blocking=True)
        first_frame = first_frame.to(device, non_blocking=True)
        target_mesh = target_mesh.to(device, non_blocking=True)
        mesh_avg = mesh_avg.to(device, non_blocking=True)

        #  Bone noise injection
        if bone_noise_sigma > 0:
            bone_matrices = inject_bone_noise(bone_matrices, sigma=bone_noise_sigma)

        with torch.amp.autocast("cuda", enabled=use_amp):
            #  Forward
            if is_categories:
                predicted_mesh = model(bone_matrices, first_frame, category_vector)
            else:
                predicted_mesh = model(bone_matrices, first_frame)

            single_avg = mesh_avg[0:1]
            B, T, D = predicted_mesh.shape

            #  DistPer (read-only, logging only)
            # Accumulate on-GPU as tensors (no per-step .item() sync); the single
            # host sync happens once per epoch in the result dict below.
            dpg_batch = predicted_mesh.new_zeros(())
            dpf_batch = predicted_mesh.new_zeros(())
            with torch.no_grad():
                for b in range(B):
                    dpg_batch = dpg_batch + DistancePercentageGlobal(
                        target_mesh[b], predicted_mesh[b], single_avg, device=device
                    )
                    dpf_batch = dpf_batch + DistancePercentagePerFrameMean(
                        target_mesh[b], predicted_mesh[b], single_avg, device=device
                    )
            dpg_batch = dpg_batch / B
            dpf_batch = dpf_batch / B

            # Flatten (B, T, D) -> (B*T, D)
            predicted_flat = predicted_mesh.reshape(B * T, D)
            target_flat = target_mesh.reshape(B * T, D)

            #  MSE
            mse_loss = criterion(predicted_flat, target_flat)

            if geometry_in_gradient and vol_weight != 0:
                volume_loss = compute_volume_loss_sequence(predicted_flat, f_t, iv, n_v)
            else:
                with torch.no_grad():
                    volume_loss = compute_volume_loss_sequence(predicted_flat, f_t, iv, n_v)

            if geometry_in_gradient and curv_weight != 0:
                curv_loss = curvature_loss_sequence(predicted_flat, rp_t, l_mat, n_v)
            else:
                with torch.no_grad():
                    curv_loss = curvature_loss_sequence(predicted_flat, rp_t, l_mat, n_v)

            if edg is not None:
                edge_needs_grad = geometry_in_gradient and edge_weight != 0
                context = torch.enable_grad() if edge_needs_grad else torch.no_grad()
                with context:
                    edge_loss = compute_edge_length_loss_sequence(
                        predicted_flat, edg, rel, n_v,
                    )
            else:
                edge_loss = torch.tensor(0.0, device=device)

            total_loss = (
                mse_weight * mse_loss
                + vol_weight * volume_loss
                + curv_weight * curv_loss
                + edge_weight * edge_loss
            )
            if geometry_in_gradient:
                backprop_loss = total_loss
            else:
                backprop_loss = mse_weight * mse_loss

        #  Backward
        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(backprop_loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = _clip_or_measure_grad_norm(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            backprop_loss.backward()
            grad_norm = _clip_or_measure_grad_norm(model.parameters(), grad_clip_norm)
            optimizer.step()

        #  Accumulate
        mse_sum += mse_loss.detach()
        dpg_sum += dpg_batch
        dpf_sum += dpf_batch
        vol_sum += volume_loss.detach()
        curv_sum += curv_loss.detach()
        edge_sum += edge_loss.detach()
        total_sum += total_loss.detach()
        grad_norm_sum += grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm
        last_predicted = predicted_flat.detach()

        if is_categories:
            per_action_mse.setdefault(action, []).append(mse_loss.detach())

    n = len(train_loader)
    result = {
        "mse": mse_sum.item() / n,
        "disperglobal": dpg_sum.item() / n,
        "disperperframemean": dpf_sum.item() / n,
        "volume": vol_sum.item() / n,
        "curv": curv_sum.item() / n,
        "edge": edge_sum.item() / n,
        "total": total_sum.item() / n,
        "grad_norm": grad_norm_sum / n,
        "predicted": last_predicted,
    }
    for act, vals in per_action_mse.items():
        result[f"mse_{act}"] = (sum(vals) / len(vals)).item()
    return result


# Single-epoch evaluation loop

def evaluate_epoch(
    model,
    eval_loader,
    criterion,
    device,
    *,
    faces_tensor=None,
    rest_pose_tensor=None,
    L=None,
    num_vertices=None,
    initial_volume=None,
    edges=None,
    rest_edge_lengths=None,
    geometry_per_action=None,
    mse_weight=1.0,
    vol_weight=0.0,
    curv_weight=0.0,
    edge_weight=0.0,
    use_amp=False,
    mode=None,
):
    """Run one evaluation epoch (no gradient).

    Same per-action / categories dispatch as :func:`train_epoch`.
    """
    model.eval()
    is_categories = geometry_per_action is not None

    mse_sum = 0.0
    dpg_sum = 0.0
    dpf_sum = 0.0
    vol_sum = 0.0
    curv_sum = 0.0
    edge_sum_val = 0.0
    total_sum = 0.0
    max_vertex_l2 = 0.0
    per_action_mse = {}
    all_predictions = []

    amp_enabled = use_amp and "cuda" in str(device)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_enabled):
        for batch in eval_loader:
            if is_categories:
                bone_matrices, first_frame, target_mesh, mesh_avg, category_vector, action_name = batch
                category_vector = category_vector.to(device, non_blocking=True)
                action = action_name[0]
                f_t, rp_t, n_v, iv, l_mat, edg, rel = geometry_per_action[action]
            else:
                bone_matrices, first_frame, target_mesh, mesh_avg = batch
                f_t, rp_t, n_v, iv = faces_tensor, rest_pose_tensor, num_vertices, initial_volume
                l_mat, edg, rel = L, edges, rest_edge_lengths

            bone_matrices = bone_matrices.to(device, non_blocking=True)
            first_frame = first_frame.to(device, non_blocking=True)
            target_mesh = target_mesh.to(device, non_blocking=True)
            mesh_avg = mesh_avg.to(device, non_blocking=True)

            if mode == "taketime":
                start_time = time.time()

            if is_categories:
                predicted_mesh = model(bone_matrices, first_frame, category_vector)
            else:
                predicted_mesh = model(bone_matrices, first_frame)

            if mode == "taketime":
                seq_len = bone_matrices.shape[1]
                elapsed = time.time() - start_time
                print(f"Time for Mesh generation for whole animation: {elapsed} seconds")
                print(f"Time for Mesh generation per frame: {elapsed / seq_len} seconds")

            single_avg = mesh_avg[0:1]
            B, T, D = predicted_mesh.shape

            dpg_batch = 0.0
            dpf_batch = 0.0
            for b in range(B):
                dpg_batch += DistancePercentageGlobal(
                    target_mesh[b], predicted_mesh[b], single_avg, device=device
                ).item()
                dpf_batch += DistancePercentagePerFrameMean(
                    target_mesh[b], predicted_mesh[b], single_avg, device=device
                ).item()
            dpg_batch /= B
            dpf_batch /= B

            predicted_flat = predicted_mesh.reshape(B * T, D)
            target_flat = target_mesh.reshape(B * T, D)
            all_predictions.append(predicted_flat.detach().cpu())

            mse_loss = criterion(predicted_flat, target_flat)
            volume_loss = compute_volume_loss_sequence(predicted_flat, f_t, iv, n_v)
            curv_loss = curvature_loss_sequence(predicted_flat, rp_t, l_mat, n_v)
            total_loss = mse_weight * mse_loss + vol_weight * volume_loss + curv_weight * curv_loss

            if edg is not None:
                edge_loss = compute_edge_length_loss_sequence(
                    predicted_flat, edg, rel, n_v,
                )
                total_loss = total_loss + edge_weight * edge_loss
            else:
                edge_loss = torch.tensor(0.0, device=device)

            mse_sum += mse_loss.item()
            dpg_sum += dpg_batch
            dpf_sum += dpf_batch
            vol_sum += volume_loss.item()
            curv_sum += curv_loss.item()
            edge_sum_val += edge_loss.item()
            total_sum += total_loss.item()

            if is_categories:
                per_action_mse.setdefault(action, []).append(mse_loss.item())

            diff = (predicted_flat - target_flat).view(-1, n_v, 3)
            batch_max = diff.norm(dim=-1).max().item()
            if batch_max > max_vertex_l2:
                max_vertex_l2 = batch_max

    n = len(eval_loader)
    result = {
        "mse": mse_sum / n,
        "disperglobal": dpg_sum / n,
        "disperperframemean": dpf_sum / n,
        "volume": vol_sum / n,
        "curv": curv_sum / n,
        "edge": edge_sum_val / n,
        "total": total_sum / n,
        "max_vertex_l2": max_vertex_l2,
        "predicted": torch.cat(all_predictions, dim=0),
    }
    for act, vals in per_action_mse.items():
        result[f"mse_{act}"] = sum(vals) / len(vals)
    return result


# File-lock append (for training_history.jsonl)

def _locked_append(filepath, text):
    """Append *text* to *filepath* with cross-process file locking."""
    lock_path = filepath + ".lock"
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.close(fd)
            break
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(lock_path) > 30:
                    os.remove(lock_path)
            except OSError:
                pass
            time.sleep(0.1)
    try:
        needs_newline = False
        if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
            with open(filepath, "rb") as fb:
                fb.seek(-1, 2)
                needs_newline = fb.read(1) != b"\n"
        with open(filepath, "a", encoding="utf-8") as f:
            if needs_newline:
                f.write("\n")
            f.write(text)
    finally:
        try:
            os.remove(lock_path)
        except OSError:
            pass


def _get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return "unknown"


TRAINING_HISTORY_FILE = "training_history.jsonl"


def log_training_results(
    action_name, character_name, model, num_epochs,
    best_epoch, best_val_loss,
    final_train_metrics, final_eval_metrics,
    best_eval_metrics, optimizer, extra=None, history_file=None,
):
    """Append one JSON-lines entry to the run-summary history file."""
    history_file = history_file or TRAINING_HISTORY_FILE
    os.makedirs(os.path.dirname(history_file) or ".", exist_ok=True)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lr = optimizer.param_groups[0]["lr"]
    wd = optimizer.param_groups[0].get("weight_decay", 0.0)

    best_mse = best_eval_metrics["mse"]
    per_vertex_l2 = math.sqrt(best_mse) if best_mse > 0 else 0.0

    train_total = final_train_metrics["total"]
    val_total = final_eval_metrics["total"]
    gap_ratio = train_total / val_total if val_total > 0 else float("inf")

    entry = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _get_git_commit(),
        "action": action_name,
        "character": character_name,
        "num_epochs": num_epochs,
        "best_epoch": best_epoch,
        "num_params": num_params,
        "learning_rate": lr,
        "weight_decay": wd,
        "optimizer": type(optimizer).__name__,
        "best_val_total_loss": best_val_loss,
        "best_eval": {
            "mse": best_eval_metrics["mse"],
            "volume": best_eval_metrics["volume"],
            "curvature": best_eval_metrics["curv"],
            "edge": best_eval_metrics.get("edge", 0.0),
            "distper_global": best_eval_metrics["disperglobal"],
            "distper_per_frame_mean": best_eval_metrics["disperperframemean"],
            "total": best_eval_metrics["total"],
            "per_vertex_l2": per_vertex_l2,
            "max_vertex_l2": best_eval_metrics.get("max_vertex_l2", 0.0),
        },
        "final_train": {
            "mse": final_train_metrics["mse"],
            "volume": final_train_metrics["volume"],
            "curvature": final_train_metrics["curv"],
            "edge": final_train_metrics.get("edge", 0.0),
            "distper_global": final_train_metrics["disperglobal"],
            "distper_per_frame_mean": final_train_metrics["disperperframemean"],
            "total": final_train_metrics["total"],
        },
        "final_eval": {
            "mse": final_eval_metrics["mse"],
            "volume": final_eval_metrics["volume"],
            "curvature": final_eval_metrics["curv"],
            "edge": final_eval_metrics.get("edge", 0.0),
            "distper_global": final_eval_metrics["disperglobal"],
            "distper_per_frame_mean": final_eval_metrics["disperperframemean"],
            "total": final_eval_metrics["total"],
        },
        "train_val_gap_ratio": gap_ratio,
    }
    for k, v in best_eval_metrics.items():
        if k.startswith("mse_"):
            entry["best_eval"][k] = v
    if extra:
        entry.update(extra)

    _locked_append(history_file, json.dumps(entry) + "\n")

    print(f"\n{'='*70}")
    print(f"TRAINING RESULTS - {action_name} ({character_name})")
    print(f"{'='*70}")
    print(f"  Best epoch:              {best_epoch} / {num_epochs}")
    print(f"  Best selection metric:   {best_val_loss:.6f}")
    print(f"  Best val MSE:            {best_eval_metrics['mse']:.6f}")
    print(f"  Best val Edge loss:      {best_eval_metrics.get('edge', 0.0):.6f}")
    print(f"  Best val DistPer global: {best_eval_metrics['disperglobal']:.2f}%")
    print(f"  Best val DistPer/frame:  {best_eval_metrics['disperperframemean']:.2f}%")
    print(f"  Per-vertex mean L2:      {per_vertex_l2:.6f}")
    print(f"  Max vertex L2 error:     {best_eval_metrics.get('max_vertex_l2', 0.0):.6f}")
    print(f"  Train/Val gap ratio:     {gap_ratio:.4f}  "
          f"{'(overfitting)' if gap_ratio < 0.8 else '(ok)'}")
    if extra and "best_fs_distper" in extra:
        print(f"  Best full-seq DistPer:   {extra['best_fs_distper']:.2f}% (epoch {best_epoch})")
    if extra and "fullseq_eval" in extra and extra["fullseq_eval"]:
        fs = extra["fullseq_eval"]
        print(f"  --- Full-Sequence (deployment) ---")
        print(f"  DistPer Global:          {fs['disperglobal']:.2f}%")
        print(f"  DistPer/frame:           {fs['disperperframemean']:.2f}%")
        print(f"  MSE:                     {fs['mse']:.6f}")
        if fs.get("max_vertex_l2", 0) > 0:
            print(f"  Max vertex L2:           {fs['max_vertex_l2']:.6f}")
        action_keys = [k for k in fs if k.startswith("mse_")]
        if action_keys:
            parts = [f"{k.replace('mse_', '')}={fs[k]:.6f}" for k in sorted(action_keys)]
            print(f"  Per-action MSE:          {', '.join(parts)}")
    print(f"  Num parameters:          {num_params:,}")
    print(f"  Results appended to:     {history_file}")
    print(f"{'='*70}\n")


# Shared geometry kwargs builder

def _geom_kwargs(faces_tensor, rest_pose_tensor, L, num_vertices,
                 initial_volume, edges, rest_edge_lengths,
                 geometry_per_action):
    """Return a dict of geometry keyword arguments for train_epoch / evaluate_epoch."""
    if geometry_per_action is not None:
        return {"geometry_per_action": geometry_per_action}
    return {
        "faces_tensor": faces_tensor,
        "rest_pose_tensor": rest_pose_tensor,
        "L": L,
        "num_vertices": num_vertices,
        "initial_volume": initial_volume,
        "edges": edges,
        "rest_edge_lengths": rest_edge_lengths,
    }


# Two-phase training orchestration

DEFAULT_TRAIN_CONFIG = {
    "phase1_lr":              1e-3,
    "phase2_lr":              1e-4,
    "warmup_epochs":          3000,
    "warmup_target_distper":  1.0,
    "num_epochs":             5000,
    "patience":               500,
    "warmup_patience":        500,
    "scheduler_patience":     150,
    "skip_phase2":            False,
    "phase2_vol_weight":      0.01,
    "phase2_curv_weight":     0.01,
    "phase2_edge_weight":     0.02,
    "geom_ramp_epochs":       300,
    "bone_noise_sigma":       0.01,
}

PER_ACTION_CONFIG = {
    "Walk": {
        "warmup_target_distper": 0.6,
        "phase2_edge_weight": 0.005,
    },
    "Jump": {
        "patience": 300,
        "warmup_target_distper": 1.0,
        "phase2_lr": 5e-5,
        "phase2_vol_weight": 0.001,
        "phase2_curv_weight": 0.001,
        "phase2_edge_weight": 0.001,
        "geom_ramp_epochs": 500,
    },
    "Turn": {
        "num_epochs": 7000,
        "warmup_target_distper": 0.8,
    },
    "LookOverShoulder": {
        "num_epochs": 7000,
        "patience": 700,
        "warmup_target_distper": 1.0,
    },
    "Categories": {
        "warmup_epochs": 7000,
        "warmup_target_distper": 1.0,
        "num_epochs": 7000,
        "patience": 700,
        "warmup_patience": 700,
        "phase2_vol_weight": 0.001,
        "phase2_curv_weight": 0.001,
        "phase2_edge_weight": 0.01,
        "geom_ramp_epochs": 200,
    },
}


def get_action_config(action_name):
    """Return a merged config dict for *action_name*."""
    cfg = dict(DEFAULT_TRAIN_CONFIG)
    cfg.update(PER_ACTION_CONFIG.get(action_name, {}))
    if os.environ.get("OVERRIDE_EPOCHS"):
        cfg["num_epochs"] = int(os.environ["OVERRIDE_EPOCHS"])
    if os.environ.get("OVERRIDE_WARMUP"):
        cfg["warmup_epochs"] = int(os.environ["OVERRIDE_WARMUP"])
    return cfg


def train_evaluate(
    model,
    train_loader,
    evaluate_loader,
    num_epochs,
    criterion,
    optimizer,
    bestModelFile,
    evaluationAnimation,
    device,
    *,
    geometry_per_action=None,
    full_seq_loader=None,
    warmup_epochs=0,
    action_config=None,
    output_label=None,
    # Geometry tensors for per-action mode
    faces_tensor=None,
    rest_pose_tensor=None,
    L=None,
    num_vertices=None,
    initial_volume=None,
    edges=None,
    rest_edge_lengths=None,
    # Callbacks
    plot_losses_fn=None,
    make_file_fn=None,
):
    """Two-phase training with optional full-sequence warm-up.

    Phase 1 (warm-up):  Full sequence, MSE-only.
    Phase 2 (main):     Full sequence + geometry losses, early stopping.

    Parameters
    ----------
    model : nn.Module
        The MotionSynthesisModel to train.
    train_loader, evaluate_loader
        DataLoaders for Phase 2 training / validation (full-sequence clips).
    full_seq_loader : DataLoader or None
        Full-sequence DataLoader for Phase 1 + deployment-condition eval.
    geometry_per_action : dict or None
        Categories mode: ``{action_name: (faces, rest, nv, vol, L, edges, rel)}``.
    faces_tensor, rest_pose_tensor, ... : Tensors
        Per-action geometry (ignored when *geometry_per_action* is set).
    plot_losses_fn : callable or None
        ``fn(train_list, eval_list, title)`` for plotting.
    make_file_fn : callable or None
        ``fn(numpy_array, name)`` for saving .npy output.
    """
    #  Merge per-action config
    cfg = dict(DEFAULT_TRAIN_CONFIG)
    if action_config:
        cfg.update(action_config)
    num_epochs = cfg.get("num_epochs", num_epochs)
    warmup_epochs = cfg.get("warmup_epochs", warmup_epochs)
    skip_phase2 = cfg.get("skip_phase2", False)

    vol_weight = cfg.get("phase2_vol_weight", 0.01)
    curv_weight = cfg.get("phase2_curv_weight", 0.01)
    phase1_mse_weight = cfg.get("phase1_mse_weight", 1.0)
    phase1_vol_weight = cfg.get("phase1_vol_weight", 0.0)
    phase1_curv_weight = cfg.get("phase1_curv_weight", 0.0)
    phase1_edge_weight = cfg.get("phase1_edge_weight", 0.0)
    geometry_in_gradient = cfg.get("geometry_in_gradient", True)
    use_early_stopping = cfg.get("use_early_stopping", True)
    use_scheduler = cfg.get("use_scheduler", True)
    use_amp = cfg.get("use_amp", True) and "cuda" in str(device)
    use_torch_compile = cfg.get("use_torch_compile", False)
    grad_clip_norm = cfg.get("grad_clip_max_norm", 50.0)

    is_categories = geometry_per_action is not None
    geom_kw = _geom_kwargs(faces_tensor, rest_pose_tensor, L, num_vertices,
                           initial_volume, edges, rest_edge_lengths,
                           geometry_per_action)

    if output_label:
        character_path = evaluationAnimation.character_name + "_" + output_label
    else:
        character_path = evaluationAnimation.character_name + "_" + evaluationAnimation.action_name
    action_name = output_label or evaluationAnimation.action_name

    print(f"Starting Training: {evaluationAnimation.character_name} / "
          f"{evaluationAnimation.action_name}")

    #  Accumulators
    loss_lists = {k: ([], []) for k in
                  ("mse", "volume", "curvature", "edge", "dpg", "dpf", "total")}
    phase1_logged_epochs = 0

    best_val_loss = float("inf")
    best_fs_distper = float("inf")
    best_fs_total = float("inf")
    best_epoch = 0
    best_eval_metrics = {}
    best_model_state = None
    last_evaluation_output = None
    training_output = None
    patience = cfg.get("patience", 500)
    patience_counter = 0

    sched_patience = cfg.get("scheduler_patience", 150)
    scheduler = None
    if use_scheduler:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=cfg.get("scheduler_factor", 0.5),
            patience=sched_patience,
            min_lr=cfg.get("min_lr", 1e-6),
        )
    bone_noise_sigma = cfg.get("bone_noise_sigma", 0.0)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    logger = TrainingLogger(
        cfg.get("training_history_dir", "training_history"),
        cfg.get("loss_plots_dir", "losses"),
        action_name,
        evaluationAnimation.character_name,
        version=cfg.get("version", "default"),
    )

    check_params(model, device)

    if use_torch_compile:
        try:
            # torch.compile is LAZY: it compiles on the first forward pass, so a
            # failure (missing/old Triton, an unsupported graph) surfaces later
            # during training - a try/except around this call cannot catch it.
            # Tell TorchDynamo to fall back to eager on any compile error so a
            # failed compile degrades to normal speed instead of crashing the run
            # (critical for unattended cloud sweeps).
            import torch._dynamo as _dynamo
            _dynamo.config.suppress_errors = True
            model = torch.compile(model, fullgraph=False)
            print("[speed] torch.compile enabled (auto-falls back to eager on failure)")
        except Exception as exc:
            print(f"[WARN] torch.compile setup failed, using eager: {exc}")

    phase1_baseline = {}

    # PHASE 1: Full-sequence warm-up
    if full_seq_loader is not None and warmup_epochs > 0:
        phase1_lr = cfg.get("phase1_lr", 1e-3)
        phase1_weight_decay = cfg.get("phase1_weight_decay", cfg.get("weight_decay", 1e-4))
        warmup_patience_max = cfg.get("warmup_patience", 500)
        warmup_target = cfg.get("warmup_target_distper", 1.0)
        warmup_target_min_epoch = cfg.get("warmup_target_min_epoch", 200)
        print(f"\n{'='*70}")
        print(f"  PHASE 1: Full-sequence warm-up ({warmup_epochs} max epochs)")
        print(f"  Config: lr={phase1_lr:.1e}  patience={warmup_patience_max}"
              f"  target_distper={warmup_target:.1f}%"
              f"  weights=({phase1_mse_weight}*mse + {phase1_vol_weight}*vol + {phase1_curv_weight}*curv + {phase1_edge_weight}*edge)"
              f"  geom_grad={geometry_in_gradient}"
              f"  Phase2 epochs={num_epochs}  skip_phase2={skip_phase2}")
        print(f"{'='*70}")

        warmup_optimizer = torch.optim.Adam(
            model.parameters(), lr=phase1_lr, weight_decay=phase1_weight_decay,
        )
        warmup_scheduler = None
        if use_scheduler:
            warmup_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                warmup_optimizer,
                mode="min",
                factor=cfg.get("warmup_scheduler_factor", 0.5),
                patience=cfg.get("warmup_scheduler_patience", 200),
                min_lr=cfg.get("warmup_min_lr", 1e-6),
            )
        best_warmup_loss = float("inf")
        best_warmup_state = None
        warmup_patience_ctr = 0
        phase1_start = time.time()

        for w_epoch in range(warmup_epochs):
            w_losses = train_epoch(
                model, full_seq_loader, criterion, warmup_optimizer, device,
                **geom_kw,
                mse_weight=phase1_mse_weight,
                vol_weight=phase1_vol_weight,
                curv_weight=phase1_curv_weight,
                edge_weight=phase1_edge_weight,
                bone_noise_sigma=bone_noise_sigma,
                scaler=scaler,
                grad_clip_norm=grad_clip_norm,
                geometry_in_gradient=geometry_in_gradient,
            )

            # Evaluate with the same weighted metric used for Phase 1 selection.
            model.eval()
            w_eval = evaluate_epoch(
                model, full_seq_loader, criterion, device,
                **geom_kw,
                mse_weight=phase1_mse_weight,
                vol_weight=phase1_vol_weight,
                curv_weight=phase1_curv_weight,
                edge_weight=phase1_edge_weight,
                use_amp=use_amp,
            )

            w_eval_mse = w_eval["mse"]
            w_eval_total = w_eval.get("total", w_eval_mse)
            if w_epoch % 100 == 0 or w_epoch == warmup_epochs - 1:
                elapsed = time.time() - phase1_start
                ep_per_sec = (w_epoch + 1) / elapsed if elapsed > 0 else 0
                cur_lr = warmup_optimizer.param_groups[0]["lr"]
                print(f"  Warmup {w_epoch:>5d}/{warmup_epochs}: "
                      f"train MSE={w_losses['mse']:.6f}  eval MSE={w_eval_mse:.6f}  "
                      f"DistPer={w_eval['disperglobal']:.2f}%  "
                      f"Vol={w_eval['volume']:.6f}  Curv={w_eval['curv']:.6f}  "
                      f"Edge={w_eval.get('edge', 0.0):.6f}  "
                      f"GradN={w_losses.get('grad_norm', 0.0):.4f}  LR={cur_lr:.1e}  "
                      f"[{elapsed/60:.1f}min, {ep_per_sec:.1f}ep/s]")

            for metric_key, train_key, eval_key in [
                ("mse", "mse", "mse"),
                ("volume", "volume", "volume"),
                ("curvature", "curv", "curv"),
                ("edge", "edge", "edge"),
                ("dpg", "disperglobal", "disperglobal"),
                ("dpf", "disperperframemean", "disperperframemean"),
                ("total", "total", "total"),
            ]:
                loss_lists[metric_key][0].append(w_losses[train_key])
                loss_lists[metric_key][1].append(w_eval[eval_key])
            phase1_logged_epochs += 1
            logger.log_epoch(
                epoch=w_epoch + 1,
                phase=1,
                lr=warmup_optimizer.param_groups[0]["lr"],
                train_metrics=w_losses,
                eval_metrics=w_eval,
            )

            # Best Phase 1 checkpoint tracking.
            if w_eval_total < best_warmup_loss:
                best_warmup_loss = w_eval_total
                warmup_patience_ctr = 0
                best_warmup_state = {k: v.clone() for k, v in _sd_module(model).state_dict().items()}
            else:
                warmup_patience_ctr += 1

            if warmup_scheduler is not None:
                old_lr = warmup_optimizer.param_groups[0]["lr"]
                warmup_scheduler.step(w_eval_total)
                new_lr = warmup_optimizer.param_groups[0]["lr"]
                if new_lr != old_lr:
                    print(f"  Warmup LR reduced: {old_lr:.2e} -> {new_lr:.2e} (epoch {w_epoch})")

            if use_early_stopping and warmup_patience_ctr >= warmup_patience_max:
                print(f"  Warmup early stop at epoch {w_epoch} (patience)")
                break

            w_distper = w_eval["disperglobal"]
            if use_early_stopping and w_distper <= warmup_target and w_epoch >= warmup_target_min_epoch:
                print(f"  Warmup target reached at epoch {w_epoch}: "
                      f"DistPer={w_distper:.2f}% <= {warmup_target:.1f}%")
                best_warmup_state = {k: v.clone() for k, v in _sd_module(model).state_dict().items()}
                best_warmup_loss = w_eval_total
                break

        # Restore best Phase 1 weights
        if best_warmup_state is not None:
            _sd_module(model).load_state_dict(best_warmup_state)
            print(f"  Restored best Phase 1 model (Total={best_warmup_loss:.6f})")
            del best_warmup_state

        # Save Phase 1 for safety-net revert
        phase1_model_path = bestModelFile + ".phase1"
        os.makedirs(os.path.dirname(bestModelFile) or ".", exist_ok=True)
        torch.save(_sd_module(model).state_dict(), phase1_model_path)

        # Measure Phase 1 baseline geometry
        model.eval()
        p1_eval = evaluate_epoch(
            model, full_seq_loader, criterion, device,
            **geom_kw,
            mse_weight=phase1_mse_weight,
            vol_weight=phase1_vol_weight,
            curv_weight=phase1_curv_weight,
            edge_weight=phase1_edge_weight,
            use_amp=use_amp,
        )
        phase1_baseline = {
            "mse": p1_eval["mse"],
            "distper": p1_eval["disperglobal"],
            "volume": p1_eval["volume"],
            "curvature": p1_eval["curv"],
            "edge": p1_eval.get("edge", 0.0),
            "total": p1_eval.get("total", p1_eval["mse"]),
        }
        print(f"\n  -- Phase 1 Baseline --")
        for k, v in phase1_baseline.items():
            print(f"  {k:12s}: {v:.6f}" + ("%" if k == "distper" else ""))

        print(f"\n  Phase 1 done. Best warmup total: {best_warmup_loss:.6f}")
        if skip_phase2:
            print(f"  skip_phase2=True - using Phase 1 model as final.")
        else:
            print(f"  Switching to Phase 2 (geometry losses)")
        print(f"{'='*70}\n")

        phase2_lr = cfg.get("phase2_lr", 1e-4)
        for pg in optimizer.param_groups:
            pg["lr"] = phase2_lr
        if use_scheduler:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=cfg.get("scheduler_factor", 0.5),
                patience=sched_patience,
                min_lr=cfg.get("min_lr", 1e-6),
            )

    #  Phase 2 geometry weight configuration
    p2_vol_target = cfg.get("phase2_vol_weight", vol_weight)
    p2_curv_target = cfg.get("phase2_curv_weight", curv_weight)
    p2_edge_target = cfg.get("phase2_edge_weight", 0.1)
    geom_ramp_epochs = cfg.get("geom_ramp_epochs", 0)
    if p2_vol_target != vol_weight or p2_curv_target != curv_weight or geom_ramp_epochs > 0:
        print(f"  Phase 2 geometry: vol={p2_vol_target}, curv={p2_curv_target}"
              f"  edge={p2_edge_target}  ramp={geom_ramp_epochs}")
    if bone_noise_sigma > 0:
        print(f"  Bone noise injection: sigma={bone_noise_sigma}")

    # PHASE 2: Skip shortcut
    if skip_phase2 and full_seq_loader is not None:
        print(f"  [skip_phase2] Skipping Phase 2 entirely.")
        best_model_state = _sd_module(model).state_dict()
        best_epoch = 0
        best_fs_distper = phase1_baseline.get("distper", float("inf"))
        best_fs_total = phase1_baseline.get("total", phase1_baseline.get("mse", float("inf")))
        best_eval_metrics = {
            "mse": phase1_baseline.get("mse", 0),
            "volume": phase1_baseline.get("volume", 0),
            "curv": phase1_baseline.get("curvature", 0),
            "edge": phase1_baseline.get("edge", 0),
            "disperglobal": phase1_baseline.get("distper", 0),
            "disperperframemean": phase1_baseline.get("distper", 0),
            "total": phase1_baseline.get("total", phase1_baseline.get("mse", 0)),
        }
        os.makedirs(os.path.dirname(bestModelFile) or ".", exist_ok=True)
        torch.save(best_model_state, bestModelFile)
        # Get output for file generation
        model.eval()
        with torch.no_grad():
            for batch in full_seq_loader:
                bone_matrices = batch[0].to(device, non_blocking=True)
                firstpose = batch[1].to(device, non_blocking=True)
                if is_categories and len(batch) > 4:
                    cat_vec = batch[4].to(device, non_blocking=True)
                    output = model(bone_matrices, firstpose, cat_vec)
                else:
                    output = model(bone_matrices, firstpose)
                last_evaluation_output = output.squeeze(0).cpu().detach().numpy()
                training_output = last_evaluation_output
                break
        num_epochs = 0

    # PHASE 2: geometry-loss training
    phase2_start_time = None
    for epoch in range(num_epochs + 1) if not skip_phase2 else []:
        if epoch == 0:
            phase2_start_time = time.time()

        # Ramped geometry weights
        ramp = min(1.0, epoch / geom_ramp_epochs) if geom_ramp_epochs > 0 else 1.0
        if geom_ramp_epochs > 0 and epoch == geom_ramp_epochs:
            print(f"  Geometry ramp complete at epoch {epoch}")
        eff_vol = p2_vol_target * ramp
        eff_curv = p2_curv_target * ramp
        eff_edge = p2_edge_target * ramp

        #  Train
        train_losses = train_epoch(
            model, train_loader, criterion, optimizer, device,
            **geom_kw,
            vol_weight=eff_vol, curv_weight=eff_curv, edge_weight=eff_edge,
            bone_noise_sigma=bone_noise_sigma,
            scaler=scaler,
            grad_clip_norm=grad_clip_norm,
            geometry_in_gradient=geometry_in_gradient,
        )

        loss_lists["mse"][0].append(train_losses["mse"])
        loss_lists["volume"][0].append(train_losses["volume"])
        loss_lists["curvature"][0].append(train_losses["curv"])
        loss_lists["edge"][0].append(train_losses["edge"])
        loss_lists["dpg"][0].append(train_losses["disperglobal"])
        loss_lists["dpf"][0].append(train_losses["disperperframemean"])
        loss_lists["total"][0].append(train_losses["total"])

        #  Full-sequence eval
        model.eval()
        eval_losses = evaluate_epoch(
            model, evaluate_loader, criterion, device,
            **geom_kw,
            vol_weight=eff_vol, curv_weight=eff_curv, edge_weight=eff_edge,
            use_amp=use_amp,
        )

        loss_lists["mse"][1].append(eval_losses["mse"])
        loss_lists["volume"][1].append(eval_losses["volume"])
        loss_lists["curvature"][1].append(eval_losses["curv"])
        loss_lists["edge"][1].append(eval_losses["edge"])
        loss_lists["dpg"][1].append(eval_losses["disperglobal"])
        loss_lists["dpf"][1].append(eval_losses["disperperframemean"])
        loss_lists["total"][1].append(eval_losses["total"])

        #  Full-sequence eval
        fs_eval_interval = cfg.get("fs_eval_interval", 5)
        fs_distper = float("inf")
        fs_total = float("inf")
        run_fs = (full_seq_loader is not None and
                  (epoch % fs_eval_interval == 0 or epoch == num_epochs))
        fs_eval = None
        if run_fs:
            model.eval()
            fs_eval = evaluate_epoch(
                model, full_seq_loader, criterion, device,
                **geom_kw,
                vol_weight=eff_vol, curv_weight=eff_curv, edge_weight=eff_edge,
                use_amp=use_amp,
            )
            fs_distper = fs_eval["disperglobal"]
            fs_total = fs_eval.get("total", fs_eval["mse"])
            if epoch % 50 == 0:
                fgt = ""
                if phase1_baseline:
                    dp_delta = fs_distper - phase1_baseline["distper"]
                    fgt = f"  Fgt={dp_delta:+.2f}%"
                elapsed = time.time() - phase2_start_time
                ep_per_sec = (epoch + 1) / elapsed if elapsed > 0 else 0
                cur_lr = optimizer.param_groups[0]["lr"]
                print(f"  [Full-seq] epoch {epoch:>5d}: MSE={fs_eval['mse']:.6f}  "
                      f"DistPer={fs_distper:.2f}%  "
                      f"Vol={fs_eval['volume']:.6f}  Curv={fs_eval['curv']:.6f}  "
                      f"Edge={fs_eval.get('edge', 0.0):.6f}  "
                      f"MaxVtxL2={fs_eval.get('max_vertex_l2', 0.0):.4f}  "
                      f"GradN={train_losses.get('grad_norm', 0.0):.4f}  "
                      f"LR={cur_lr:.1e}{fgt}  "
                      f"[{elapsed/60:.1f}min, {ep_per_sec:.1f}ep/s]")
                action_keys = [k for k in fs_eval if k.startswith("mse_")]
                if action_keys:
                    parts = [f"{k.replace('mse_', '')}={fs_eval[k]:.6f}"
                             for k in sorted(action_keys)]
                    print(f"            per-action MSE: {', '.join(parts)}")

        logger.log_epoch(
            epoch=phase1_logged_epochs + epoch + 1,
            phase=2,
            lr=optimizer.param_groups[0]["lr"],
            train_metrics=train_losses,
            eval_metrics=fs_eval if fs_eval is not None else eval_losses,
            extra={
                "window_eval_total_loss": eval_losses.get("total", 0.0),
                "full_sequence_eval": fs_eval is not None,
            },
        )

        #  Model selection
        def _save_best():
            os.makedirs(os.path.dirname(bestModelFile) or ".", exist_ok=True)
            temp_path = bestModelFile + ".tmp"
            torch.save(_sd_module(model).state_dict(), temp_path)
            for _attempt in range(5):
                try:
                    os.replace(temp_path, bestModelFile)
                    break
                except PermissionError:
                    time.sleep(0.1)

        if run_fs and fs_total < best_fs_total:
            best_fs_total = fs_total
            best_fs_distper = fs_distper
            best_epoch = epoch
            patience_counter = 0
            best_eval_metrics = {
                "mse": fs_eval["mse"],
                "volume": fs_eval.get("volume", 0.0),
                "curv": fs_eval.get("curv", 0.0),
                "edge": fs_eval.get("edge", 0.0),
                "max_vertex_l2": fs_eval.get("max_vertex_l2", 0.0),
                "disperglobal": fs_eval["disperglobal"],
                "disperperframemean": fs_eval["disperperframemean"],
                "total": fs_eval.get("total", 0.0),
            }
            for k, v in fs_eval.items():
                if k.startswith("mse_"):
                    best_eval_metrics[k] = v
            best_model_state = _sd_module(model).state_dict()
            last_evaluation_output = eval_losses["predicted"].cpu().detach().numpy()
            training_output = train_losses["predicted"].cpu().detach().numpy()
            _save_best()
        elif run_fs:
            patience_counter += 1
        elif eval_losses["total"] < best_val_loss:
            best_val_loss = eval_losses["total"]
            best_epoch = epoch
            patience_counter = 0
            best_eval_metrics = {
                "mse": eval_losses["mse"],
                "volume": eval_losses["volume"],
                "curv": eval_losses["curv"],
                "edge": eval_losses["edge"],
                "disperglobal": eval_losses["disperglobal"],
                "disperperframemean": eval_losses["disperperframemean"],
                "total": eval_losses["total"],
            }
            best_model_state = _sd_module(model).state_dict()
            last_evaluation_output = eval_losses["predicted"].cpu().detach().numpy()
            training_output = train_losses["predicted"].cpu().detach().numpy()
            _save_best()
        else:
            patience_counter += 1

        # LR scheduler step
        if scheduler is not None:
            old_lr = optimizer.param_groups[0]["lr"]
            if run_fs:
                scheduler.step(fs_total)
            elif full_seq_loader is None:
                scheduler.step(eval_losses["total"])
            new_lr = optimizer.param_groups[0]["lr"]
            if new_lr != old_lr:
                print(f"  LR reduced: {old_lr:.2e} -> {new_lr:.2e} (epoch {epoch})")

        if use_early_stopping and patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch} (no improvement for {patience} epochs, "
                  f"best epoch {best_epoch}, TotalLoss={best_fs_total:.6f}, "
                  f"DistPer={best_fs_distper:.2f}%)")
            break

    # Phase 2 safety net
    distper_tolerance = cfg.get("distper_tolerance", 1.5)
    phase1_model_path = bestModelFile + ".phase1"

    if phase1_baseline and not skip_phase2:
        _apply_safety_net(
            model, device, bestModelFile, phase1_model_path,
            best_fs_distper, best_eval_metrics, phase1_baseline,
            distper_tolerance,
        )

    # Clean up Phase 1 temp
    if os.path.exists(phase1_model_path):
        try:
            os.remove(phase1_model_path)
        except OSError:
            pass

    # Final full-sequence evaluation
    fullseq_metrics = None
    if full_seq_loader is not None:
        if os.path.exists(bestModelFile):
            _sd_module(model).load_state_dict(
                torch.load(bestModelFile, map_location=device, weights_only=True)
            )
        model.eval()
        final_mse_weight = phase1_mse_weight if skip_phase2 else 1.0
        final_vol_weight = phase1_vol_weight if skip_phase2 else vol_weight
        final_curv_weight = phase1_curv_weight if skip_phase2 else curv_weight
        final_edge_weight = phase1_edge_weight if skip_phase2 else cfg.get("phase2_edge_weight", 0.0)
        fs_final = evaluate_epoch(
            model, full_seq_loader, criterion, device,
            **geom_kw,
            mse_weight=final_mse_weight,
            vol_weight=final_vol_weight,
            curv_weight=final_curv_weight,
            edge_weight=final_edge_weight,
            use_amp=use_amp,
        )
        fullseq_metrics = {
            "mse": fs_final["mse"],
            "volume": fs_final["volume"],
            "curv": fs_final["curv"],
            "edge": fs_final.get("edge", 0.0),
            "max_vertex_l2": fs_final.get("max_vertex_l2", 0.0),
            "disperglobal": fs_final["disperglobal"],
            "disperperframemean": fs_final["disperperframemean"],
            "total": fs_final["total"],
        }
        for k, v in fs_final.items():
            if k.startswith("mse_"):
                fullseq_metrics[k] = v

        print(f"\n{'='*70}")
        print(f"  FULL-SEQUENCE EVALUATION (best model, deployment condition)")
        print(f"{'='*70}")
        print(f"  MSE:              {fullseq_metrics['mse']:.6f}")
        print(f"  Max vertex L2:    {fullseq_metrics['max_vertex_l2']:.6f}")
        print(f"  DistPer Global:   {fullseq_metrics['disperglobal']:.2f}%")
        print(f"  DistPer/frame:    {fullseq_metrics['disperperframemean']:.2f}%")
        print(f"  Volume loss:      {fullseq_metrics['volume']:.6f}")
        print(f"  Curvature loss:   {fullseq_metrics['curv']:.6f}")
        print(f"  Edge loss:        {fullseq_metrics['edge']:.6f}")
        print(f"  Total loss:       {fullseq_metrics['total']:.6f}")
        action_keys = [k for k in fullseq_metrics if k.startswith("mse_")]
        if action_keys:
            parts = [f"{k.replace('mse_', '')}={fullseq_metrics[k]:.6f}"
                     for k in sorted(action_keys)]
            print(f"  Per-action MSE:   {', '.join(parts)}")
        if phase1_baseline:
            p1 = phase1_baseline
            print(f"  -- Phase 1 -> Phase 2 comparison --")
            print(f"  DistPer:   {p1['distper']:.2f}%  ->  "
                  f"{fullseq_metrics['disperglobal']:.2f}%  "
                  f"({'improved' if fullseq_metrics['disperglobal'] <= p1['distper'] else 'FORGETTING'})")
            if p1["volume"] > 0:
                print(f"  Volume:    {p1['volume']:.6f}  ->  {fullseq_metrics['volume']:.6f}  "
                      f"({(1 - fullseq_metrics['volume']/p1['volume'])*100:+.0f}%)")
            if p1["curvature"] > 0:
                print(f"  Curvature: {p1['curvature']:.6f}  ->  {fullseq_metrics['curv']:.6f}  "
                      f"({(1 - fullseq_metrics['curv']/p1['curvature'])*100:+.0f}%)")
            if p1.get("edge", 0) > 0:
                print(f"  Edge:      {p1['edge']:.6f}  ->  {fullseq_metrics['edge']:.6f}  "
                      f"({(1 - fullseq_metrics['edge']/p1['edge'])*100:+.0f}%)")
        print(f"{'='*70}\n")

    #  Plotting
    written_plots = logger.write_plots(
        loss_lists,
        phase_boundary=phase1_logged_epochs if phase1_logged_epochs else None,
    )
    if written_plots:
        print(f"Saved {len(written_plots)} timestamped loss plots to {logger.plots_dir}")
    plot_name = evaluationAnimation.character_name + " " + (output_label or evaluationAnimation.action_name)
    if not written_plots and plot_losses_fn and loss_lists["mse"][0]:
        plot_losses_fn(loss_lists["mse"][0], loss_lists["mse"][1], "MSE " + plot_name)
        plot_losses_fn(loss_lists["volume"][0], loss_lists["volume"][1], "Volume Loss " + plot_name)
        plot_losses_fn(loss_lists["curvature"][0], loss_lists["curvature"][1], "Curvature Loss " + plot_name)
        plot_losses_fn(loss_lists["edge"][0], loss_lists["edge"][1], "Edge Loss " + plot_name)
        plot_losses_fn(loss_lists["dpg"][0], loss_lists["dpg"][1], "Distance Percentage Global " + plot_name)
        plot_losses_fn(loss_lists["dpf"][0], loss_lists["dpf"][1], "Distance Percentage per Frame Mean " + plot_name)
        plot_losses_fn(loss_lists["total"][0], loss_lists["total"][1], "Total Loss " + plot_name)

    if training_output is not None:
        print(f"Training output shape: {training_output.shape}, "
              f"evaluation output shape: {last_evaluation_output.shape}")
        if make_file_fn:
            make_file_fn(training_output, character_path + "_training")
            make_file_fn(last_evaluation_output, character_path + "_evaluation")

    #  Log results
    def _last_or_zero(lst):
        return lst[-1] if lst else 0

    final_train = {
        "mse": _last_or_zero(loss_lists["mse"][0]),
        "volume": _last_or_zero(loss_lists["volume"][0]),
        "curv": _last_or_zero(loss_lists["curvature"][0]),
        "edge": _last_or_zero(loss_lists["edge"][0]),
        "disperglobal": _last_or_zero(loss_lists["dpg"][0]),
        "disperperframemean": _last_or_zero(loss_lists["dpf"][0]),
        "total": _last_or_zero(loss_lists["total"][0]),
    }
    final_eval = {
        "mse": _last_or_zero(loss_lists["mse"][1]),
        "volume": _last_or_zero(loss_lists["volume"][1]),
        "curv": _last_or_zero(loss_lists["curvature"][1]),
        "edge": _last_or_zero(loss_lists["edge"][1]),
        "disperglobal": _last_or_zero(loss_lists["dpg"][1]),
        "disperperframemean": _last_or_zero(loss_lists["dpf"][1]),
        "total": _last_or_zero(loss_lists["total"][1]),
    }

    action_name = output_label or evaluationAnimation.action_name
    extra_data = {}
    if fullseq_metrics:
        extra_data["fullseq_eval"] = fullseq_metrics
    extra_data["best_fs_distper"] = best_fs_distper
    if phase1_baseline:
        extra_data["phase1_baseline"] = phase1_baseline
    extra_data["version"] = cfg.get("version", "default")
    extra_data["epoch_log_file"] = logger.epoch_log_path
    if written_plots:
        extra_data["loss_plot_files"] = written_plots
    extra_data["action_config"] = {k: v for k, v in cfg.items() if not callable(v)}

    selection_metric = best_fs_total if full_seq_loader is not None else best_val_loss
    log_training_results(
        action_name, evaluationAnimation.character_name, model, num_epochs,
        best_epoch, selection_metric,
        final_train, final_eval, best_eval_metrics, optimizer,
        extra=extra_data if extra_data else None,
        history_file=cfg.get("training_history_file", TRAINING_HISTORY_FILE),
    )

    return last_evaluation_output


# Safety-net revert logic

def _apply_safety_net(model, device, bestModelFile, phase1_model_path,
                      best_fs_distper, best_eval_metrics, phase1_baseline,
                      distper_tolerance):
    """Revert to Phase 1 model if Phase 2 degraded DistPer beyond tolerance."""
    if best_fs_distper > phase1_baseline["distper"] + distper_tolerance:
        pct_worse = best_fs_distper - phase1_baseline["distper"]
        print(f"\n  *** SAFETY NET TRIGGERED ***")
        print(f"  Phase 2 DistPer ({best_fs_distper:.2f}%) > "
              f"Phase 1 ({phase1_baseline['distper']:.2f}%) + "
              f"tolerance ({distper_tolerance:.1f}%)  "
              f"[+{pct_worse:.2f}% degradation]")
        print(f"  Reverting to Phase 1 model.")
        _revert_to_phase1(model, device, bestModelFile, phase1_model_path,
                          best_eval_metrics, phase1_baseline)

    elif best_fs_distper > phase1_baseline["distper"]:
        pct_worse = best_fs_distper - phase1_baseline["distper"]
        p2_vol = best_eval_metrics.get("volume", 0)
        p2_curv = best_eval_metrics.get("curv", 0)
        p2_edge = best_eval_metrics.get("edge", 0)
        p1_vol = phase1_baseline["volume"]
        p1_curv = phase1_baseline["curvature"]
        p1_edge = phase1_baseline.get("edge", 0)
        vol_improved = p2_vol < p1_vol
        curv_improved = p2_curv < p1_curv
        edge_improved = p1_edge > 0 and p2_edge < p1_edge

        if vol_improved or curv_improved or edge_improved:
            gains = []
            if vol_improved:
                gains.append(f"Vol {p1_vol:.4f}->{p2_vol:.4f}")
            if curv_improved:
                gains.append(f"Curv {p1_curv:.4f}->{p2_curv:.4f}")
            if edge_improved:
                gains.append(f"Edge {p1_edge:.4f}->{p2_edge:.4f}")
            print(f"\n  Phase 2 DistPer +{pct_worse:.2f}% vs Phase 1 "
                  f"(within {distper_tolerance:.1f}% tolerance, "
                  f"geometry improved: {', '.join(gains)} - keeping Phase 2 model)")
        else:
            print(f"\n  *** SAFETY NET TRIGGERED (no geometry gain) ***")
            print(f"  Phase 2 DistPer +{pct_worse:.2f}% vs Phase 1 "
                  f"and no geometry improvement")
            print(f"  Reverting to Phase 1 model.")
            _revert_to_phase1(model, device, bestModelFile, phase1_model_path,
                              best_eval_metrics, phase1_baseline)


def _revert_to_phase1(model, device, bestModelFile, phase1_model_path,
                      best_eval_metrics, phase1_baseline):
    """Load Phase 1 weights and overwrite the best model file."""
    p1_state = torch.load(phase1_model_path, map_location=device, weights_only=True)
    _sd_module(model).load_state_dict(p1_state)
    torch.save(p1_state, bestModelFile)
    # Update metrics in-place
    best_eval_metrics.update({
        "mse": phase1_baseline["mse"],
        "volume": phase1_baseline["volume"],
        "curv": phase1_baseline["curvature"],
        "edge": phase1_baseline.get("edge", 0.0),
        "disperglobal": phase1_baseline["distper"],
        "disperperframemean": phase1_baseline["distper"],
        "total": phase1_baseline["mse"],
    })
