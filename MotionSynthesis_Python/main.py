#!/usr/bin/env python
"""CLI entry point for motion-synthesis training, evaluation, and export.

Usage::

    python main.py train Walk
    python main.py train --all
    python main.py train Categories
    python main.py evaluate Walk
    python main.py compute-pca
    python main.py compute-pca Walk
    python main.py synthesis

Unity export (ONNX + latent .bytes) is handled by export/export_unity.py.
"""
from __future__ import annotations

import argparse
import datetime
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Local packages
from config_loader import flatten_for_trainer, load_config, VERSION_PRESETS

# Valid --version choices, derived from the registered presets so that new presets
# (e.g. the *_fullseq variants) are accepted automatically and the CLI can
# never drift from config_loader.VERSION_PRESETS.
_VERSION_CHOICES = sorted(VERSION_PRESETS)
from data.datasets import (
    Animation,
    AnimationCategory,
    CustomDataset,
)
from data.loading import (
    AvgMeshVerticesCalculation,
    get_geometry_data_for_animation,
    load_animations_from_folders,
)
from models import MotionSynthesisModel, load_checkpoint
from training.augmentation import augment_speed_variants, augment_speed_variants_category
from training.trainer import train_evaluate

# Configuration
BASE_NPY_PATH = "npy_files/Paladin"
ALL_ACTIONS = ["Walk", "Jump", "Turn", "LookOverShoulder"]
CATEGORY_VECTORS = {
    "Walk":             [0.0, 0.0, 0.0, 1.0],
    "Jump":             [0.0, 0.0, 1.0, 0.0],
    "Turn":             [0.0, 1.0, 0.0, 0.0],
    "LookOverShoulder": [1.0, 0.0, 0.0, 0.0],
}
# Deployed checkpoints (read-only): evaluate / export / synthesis load from here.
SUBMITTED_CHECKPOINTS_DIR = "lstm_attn_pca_model/checkpoints"
# `train` writes new checkpoints here to avoid overwriting the deployed ones.
TRAINED_MODELS_DIR = "trained_models"


# Helpers

def _setup_logging(label: str | None):
    """Tee stdout/stderr to a log file."""
    if not label:
        return
    log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            f"train_{label}.log")
    log_fh = open(log_path, "a", encoding="utf-8")

    class _Tee:
        def __init__(self, *streams):
            self.streams = streams
        def write(self, data):
            for s in self.streams:
                s.write(data)
                s.flush()
        def flush(self):
            for s in self.streams:
                s.flush()

    sys.stdout = _Tee(sys.__stdout__, log_fh)
    sys.stderr = _Tee(sys.__stderr__, log_fh)
    print(f"\n{'='*70}")
    print(f"  New run: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}")
    print(f"Logging to {log_path}")


def _print_device_info(device):
    print(f"Device: {device}")
    print(f"Torch: {torch.__version__}")
    print(f"CUDA build: {torch.version.cuda}")
    print(f"cuDNN: {torch.backends.cudnn.version()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")


def _configured_actions(config):
    actions = config.get("actions", [])
    names = [entry["name"] for entry in actions if "name" in entry]
    return names or list(ALL_ACTIONS)


def _category_vectors_from_config(config):
    actions = config.get("actions", [])
    if not actions:
        return dict(CATEGORY_VECTORS)
    vector_size = max(entry.get("category_index", idx) for idx, entry in enumerate(actions)) + 1
    vectors = {}
    for idx, entry in enumerate(actions):
        name = entry["name"]
        category_index = entry.get("category_index", idx)
        vector = [0.0] * vector_size
        vector[category_index] = 1.0
        vectors[name] = vector
    return vectors


def _dataloader_kwargs(config, device, *, shuffle):
    # The datasets pre-load some tensors onto `device` (e.g. the average mesh is
    # moved to CUDA during loading). When `device` is CUDA this makes both
    # pin_memory and multiprocessing workers invalid:
    #   - pin_memory can only pin CPU tensors ("cannot pin torch.cuda.FloatTensor"),
    #   - num_workers>0 would share CUDA tensors across processes (unsafe / warns
    #     "Producer process ... shared CUDA tensors").
    # Pinning/prefetch also give no benefit when data already lives on the GPU,
    # so force single-process, no-pin on CUDA and honor config only on CPU.
    on_cuda = getattr(device, "type", str(device)) == "cuda"
    if on_cuda:
        return {"shuffle": shuffle, "pin_memory": False, "num_workers": 0}
    return {
        "shuffle": shuffle,
        "pin_memory": bool(config.get("pin_memory", False)),
        "num_workers": int(config.get("num_workers", 0) or 0),
    }


def _load_pca_basis(action_name, pca_basis_dir="pca_basis"):
    """Load PCA basis .npz if available, else return None."""
    pca_path = os.path.join(pca_basis_dir, f"pca_{action_name}.npz")
    if os.path.exists(pca_path):
        data = np.load(pca_path)
        basis = {
            "V_pca": data["V_pca"],
            "mean_delta": data["mean_delta"],
        }
        if "explained_variance" in data:
            basis["explained_variance"] = data["explained_variance"]
        if "rest_pose" in data:
            basis["rest_pose"] = data["rest_pose"]
        K = basis["V_pca"].shape[0]
        if "explained_variance_ratio" in data:
            cumvar = np.cumsum(data["explained_variance_ratio"])
            print(f"[PCA] Loaded {pca_path}: K={K}, cumulative variance={cumvar[-1]*100:.2f}%")
        else:
            print(f"[PCA] Loaded {pca_path}: K={K}")
        return basis
    else:
        print(f"[PCA] No basis found at {pca_path} - run 'compute-pca' first "
              f"(the decoder requires a PCA basis).")
        return None


def _maybe_load_pca_basis(action_name, config):
    return _load_pca_basis(action_name, config.get("pca_basis_dir", "pca_basis"))


def _make_model(action_name, input_size, output_size, device, config, pca_basis=None):
    """Build a fresh lstm_attn_pca model from a flattened training config."""
    category_size = int(config.get("category_size", 4)) if action_name == "Categories" else None
    return MotionSynthesisModel(
        input_size=input_size,
        hidden_size=config.get("hidden_size", 40),
        num_layers=config.get("num_layers", 2),
        output_size=output_size,
        pca_basis=pca_basis,
        device=device,
        category_size=category_size,
        fc_hidden=config.get("fc_hidden", 128),
        proj_dim=config.get("proj_dim", 128),
        encoder_dropout=config.get("encoder_dropout", 0.05),
        first_pose_dropout=config.get("first_pose_dropout", 0.1),
    )


def _safe_load_state_dict(model, path, device):
    """Load a checkpoint, tolerating missing/unexpected keys (for PCA buffers)."""
    if not os.path.exists(path):
        print(f"  No checkpoint at {path}, using fresh weights.")
        return
    state = torch.load(path, map_location=device, weights_only=True)
    # Defensive: strip torch.compile's "_orig_mod." prefix because torch.compile
    # wraps the module, so a checkpoint saved from the compiled model carries it.
    if isinstance(state, dict) and any(k.startswith("_orig_mod.") for k in state):
        state = {
            (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
            for k, v in state.items()
        }
    try:
        missing, unexpected = model.load_state_dict(state, strict=False)
    except RuntimeError as exc:
        print(f"  Existing checkpoint is incompatible with this config; starting fresh. ({exc})")
        return
    if missing:
        print(f"  Missing keys: {missing}")
    if unexpected:
        print(f"  Unexpected keys: {unexpected}")


def makeFile(data, name):
    """Save a numpy array to npy_files/Paladin/ (matches original path structure)."""
    path = os.path.join("npy_files", "Paladin", name + ".npy")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, data)
    print(f"Saved {path}")


def plot_losses(train_list, eval_list, title):
    """Plot train vs eval loss curves (matplotlib, non-blocking)."""
    try:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(train_list, label="Train")
        plt.plot(eval_list, label="Eval")
        plt.title(title)
        plt.legend()
        os.makedirs("plots", exist_ok=True)
        plt.savefig(f"plots/{title.replace(' ', '_')}.png", dpi=600)
        plt.close()
    except Exception:
        pass  # matplotlib may not be available


# Synthesis helpers (motion blending)

def ensure_batch_dim(x):
    """Ensure tensor has a batch dimension (B, T, F)."""
    if x.dim() == 2:  # (T, F)
        x = x.unsqueeze(0)
    return x


def pad_to_length(x, target_len):
    """Zero-pad sequence to target_len along dim=1."""
    current_len = x.size(1)
    if current_len == target_len:
        return x
    pad_len = target_len - current_len
    pad_tensor = torch.zeros(x.size(0), pad_len, x.size(2),
                             device=x.device, dtype=x.dtype)
    return torch.cat([x, pad_tensor], dim=1)


def resize_seq(x, target_len):
    """Resample sequence along dim=1 using linear interpolation."""
    if x.size(1) == target_len:
        return x
    x = x.permute(0, 2, 1)
    x = torch.nn.functional.interpolate(
        x, size=target_len, mode='linear', align_corners=False
    )
    return x.permute(0, 2, 1)


def slerp(a, b, t):
    """Spherical linear interpolation between tensors a and b."""
    a_norm = a / torch.norm(a, dim=-1, keepdim=True)
    b_norm = b / torch.norm(b, dim=-1, keepdim=True)
    dot = (a_norm * b_norm).sum(-1, keepdim=True).clamp(-1, 1)
    omega = torch.acos(dot)
    so = torch.sin(omega)
    # Fallback to linear interpolation when vectors are nearly parallel
    safe = so.abs() > 1e-6
    result = torch.where(
        safe,
        (torch.sin((1 - t) * omega) / (so + 1e-8)) * a + (torch.sin(t * omega) / (so + 1e-8)) * b,
        (1 - t) * a + t * b,
    )
    return result


def synthesis(modelWalk, modelJump, modelTurn, modelLookOverShoulder,
              evalDataWalk, evalDataJump, evalDataTurn, evalDataLookOverShoulder,
              device):
    """Cross-action motion blending via encoder feature interpolation."""

    modelWalk.set_evaluation_mode()
    modelJump.set_evaluation_mode()
    modelTurn.set_evaluation_mode()
    modelLookOverShoulder.set_evaluation_mode()

    with torch.no_grad():
        for _, (bone_matricesWalk, first_pose_walking, _, _) in enumerate(evalDataWalk):
            bone_matricesWalk = ensure_batch_dim(bone_matricesWalk).to(device)
            first_pose_walking = first_pose_walking.to(device)
            encoder_boneWalk, (_, _) = modelWalk.encoder(bone_matricesWalk)

        for _, (bone_matricesJump, first_pose_jump, _, _) in enumerate(evalDataJump):
            bone_matricesJump = ensure_batch_dim(bone_matricesJump).to(device)
            first_pose_jump = first_pose_jump.to(device)
            encoder_boneJump, (_, _) = modelJump.encoder(bone_matricesJump)

        for _, (bone_matricesTurn, first_pose_turn, _, _) in enumerate(evalDataTurn):
            bone_matricesTurn = ensure_batch_dim(bone_matricesTurn).to(device)
            first_pose_turn = first_pose_turn.to(device)
            encoder_boneTurn, (_, _) = modelTurn.encoder(bone_matricesTurn)

        for _, (bone_matricesLOS, first_pose_los, _, _) in enumerate(evalDataLookOverShoulder):
            bone_matricesLOS = ensure_batch_dim(bone_matricesLOS).to(device)
            first_pose_los = first_pose_los.to(device)
            encoder_boneLOS, (_, _) = modelLookOverShoulder.encoder(bone_matricesLOS)

        rest_walk = first_pose_walking.view(1, 1, -1)
        rest_jump = first_pose_jump.view(1, 1, -1)
        rest_turn = first_pose_turn.view(1, 1, -1)
        rest_los = first_pose_los.view(1, 1, -1)

        def _blend_and_save(enc_a, enc_b, rest, model, name, t=0.5):
            max_len = max(enc_a.size(1), enc_b.size(1))
            a = resize_seq(enc_a, max_len)
            b = resize_seq(enc_b, max_len)
            blended = slerp(a, b, t)
            dec_in = torch.cat((blended, blended), dim=-1)
            out = model.decoder(dec_in) + rest
            out = out.squeeze(0).cpu().detach().numpy()
            makeFile(out, name)

        # Walk & Jump blends
        max_seq_len = max(encoder_boneWalk.size(1), encoder_boneJump.size(1))
        encoder_boneWalk = resize_seq(encoder_boneWalk, max_seq_len)
        encoder_boneJump = resize_seq(encoder_boneJump, max_seq_len)

        blended_features_WalkJump = slerp(encoder_boneWalk, encoder_boneJump, 0.5)
        decoder_inputs_WalkJump = torch.cat((blended_features_WalkJump, blended_features_WalkJump), dim=-1)

        # Jump-style
        out = modelJump.decoder(decoder_inputs_WalkJump) + rest_jump
        makeFile(out.squeeze(0).cpu().detach().numpy(), "synthesis_Jump_Walk")

        for t_val, label_a, label_b in [
            (0.3, "30_70_JumpFirst", "70_30_WalkFirst"),
            (0.4, "40_60_JumpFirst", "60_40_WalkFirst"),
            (0.2, "20_80_JumpFirst", "80_20_WalkFirst"),
        ]:
            blended1 = slerp(encoder_boneWalk, encoder_boneJump, t_val)
            blended2 = slerp(encoder_boneWalk, encoder_boneJump, 1 - t_val)
            dec_in = torch.cat((blended2, blended1), dim=-1)
            out = (modelJump.decoder(dec_in) + rest_jump).squeeze(0).cpu().detach().numpy()
            makeFile(out, f"synthesis_Jump_Walk_{label_a}")
            dec_in = torch.cat((blended1, blended2), dim=-1)
            out = (modelJump.decoder(dec_in) + rest_jump).squeeze(0).cpu().detach().numpy()
            makeFile(out, f"synthesis_Jump_Walk_{label_b}")

        # Walk-style of Walk+Jump
        out = (modelLookOverShoulder.decoder(decoder_inputs_WalkJump) + rest_los).squeeze(0).cpu().detach().numpy()
        makeFile(out, "synthesis_Walk&Jump_LookOverShoulder")

        out = (modelWalk.decoder(decoder_inputs_WalkJump) + rest_walk).squeeze(0).cpu().detach().numpy()
        makeFile(out, "synthesis_Walk_Jump")

        for t_val, label_a, label_b in [
            (0.3, "30_70_JumpFirst", "70_30_WalkFirst"),
            (0.4, "40_60_JumpFirst", "60_40_WalkFirst"),
            (0.2, "20_80_JumpFirst", "80_20_WalkFirst"),
        ]:
            blended1 = slerp(encoder_boneJump, encoder_boneWalk, t_val)
            blended2 = slerp(encoder_boneJump, encoder_boneWalk, 1 - t_val)
            dec_in = torch.cat((blended2, blended1), dim=-1)
            out = (modelWalk.decoder(dec_in) + rest_walk).squeeze(0).cpu().detach().numpy()
            makeFile(out, f"synthesis_Walk_Jump_{label_a}")
            dec_in = torch.cat((blended1, blended2), dim=-1)
            out = (modelWalk.decoder(dec_in) + rest_walk).squeeze(0).cpu().detach().numpy()
            makeFile(out, f"synthesis_Walk_Jump_{label_b}")

        # Walk & Turn blends
        max_seq_len = max(encoder_boneWalk.size(1), encoder_boneTurn.size(1))
        encoder_boneWalk = resize_seq(encoder_boneWalk, max_seq_len)
        encoder_boneTurn = resize_seq(encoder_boneTurn, max_seq_len)

        blended_features_WalkTurn = slerp(encoder_boneTurn, encoder_boneWalk, 0.5)
        decoder_inputs_WalkTurn = torch.cat((blended_features_WalkTurn, blended_features_WalkTurn), dim=-1)

        out = (modelTurn.decoder(decoder_inputs_WalkTurn) + rest_turn).squeeze(0).cpu().detach().numpy()
        makeFile(out, "synthesis_Turn_Walk")
        out = (modelWalk.decoder(decoder_inputs_WalkTurn) + rest_walk).squeeze(0).cpu().detach().numpy()
        makeFile(out, "synthesis_Walk_Turn")

        # Walk & LookOverShoulder blends
        max_seq_len = max(encoder_boneWalk.size(1), encoder_boneLOS.size(1))
        encoder_boneWalk = resize_seq(encoder_boneWalk, max_seq_len)
        encoder_boneLOS = resize_seq(encoder_boneLOS, max_seq_len)

        blended_features_WalkLOS = (encoder_boneWalk + encoder_boneLOS) / 2
        decoder_inputs_WalkLOS = torch.cat((blended_features_WalkLOS, blended_features_WalkLOS), dim=-1)

        out = (modelLookOverShoulder.decoder(decoder_inputs_WalkLOS) + rest_los).squeeze(0).cpu().detach().numpy()
        makeFile(out, "synthesis_LookOverShoulder_Walk")
        out = (modelWalk.decoder(decoder_inputs_WalkLOS) + rest_walk).squeeze(0).cpu().detach().numpy()
        makeFile(out, "synthesis_Walk_LookOverShoulder")


def CategoriesSynthesis(model, evalTrain, device):
    """Synthesize motion from the categories model with a custom category vector."""
    model.set_evaluation_mode()

    with torch.no_grad():
        for _, (bone_matrices, firstpose, _, _, _, _) in enumerate(evalTrain):
            bone_matrices = bone_matrices.to(device)
            firstpose = firstpose.to(device)

            category = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device).unsqueeze(0)
            output = model(bone_matrices, firstpose, category)
            output = output.squeeze(0).cpu().detach().numpy()

        print(output.shape)
        makeFile(output, "Categories")


# Subcommand: train

def cmd_train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    _print_device_info(device)

    run_config = load_config(getattr(args, "version", None), getattr(args, "config", None))
    base_npy_path = run_config.get("character", {}).get("data_path", BASE_NPY_PATH)
    all_actions = _configured_actions(run_config)
    category_vectors = _category_vectors_from_config(run_config)

    # TF32 matmuls: speedup on the big first-pose/decoder Linears (23,475<->128).
    # Off by default so FP32 runs are reproducible; enable via a custom --config
    # with training.gpu.tf32: true.
    # NOTE: TF32 is not bit-identical to FP32; treat as metric-compatible only.
    use_tf32 = bool(run_config.get("training", {}).get("gpu", {}).get("tf32", False))
    torch.backends.cuda.matmul.allow_tf32 = use_tf32
    torch.backends.cudnn.allow_tf32 = use_tf32
    if use_tf32:
        torch.set_float32_matmul_precision("high")
        print("[speed] TF32 matmuls enabled (metric-compatible, not bitwise FP32)")

    action = args.action
    is_all = action is None or action == "all"
    is_per_action = action == "per-action"
    is_categories = action == "Categories"
    actions_to_train = all_actions if (is_all or is_per_action) else ([action] if not is_categories else [])

    # Load all animations
    all_animations = load_animations_from_folders(base_npy_path, device)
    if not all_animations:
        print(f"ERROR: No animation data found in {base_npy_path}. "
              "Each sub-folder needs *bone_transforms*.npy and *deformed_vertices*.npy.")
        return

    first_clip = next(iter(all_animations.values()))[0]
    input_size = first_clip.bones_matrices.size(1)
    output_size = first_clip.mesh_data.size(1)

    os.makedirs(run_config.get("paths", {}).get("loss_plots", "losses"), exist_ok=True)

    # --- Per-action training ---
    for act in actions_to_train:
        cfg = flatten_for_trainer(run_config, act)
        _setup_logging(act)
        print(f"\n{'='*70}\n  Training: {act}\n{'='*70}")

        samples = all_animations.get(act, [])
        if not samples:
            print(f"  [SKIP] No animation data found for '{act}'. "
                  f"Available actions: {list(all_animations.keys())}")
            continue
        if cfg.get("use_speed_augmentation", True):
            speed_factors = tuple(cfg.get("speed_factors", (0.8, 1.2)))
            augmented = augment_speed_variants(samples, speed_factors)
            print(f"Augmentation: {len(samples)} -> {len(augmented)} clips")
        else:
            augmented = list(samples)
            print(f"Augmentation disabled: {len(samples)} clips")

        fullseq_loader = DataLoader(
            CustomDataset(samples[:1]),
            batch_size=1,
            **_dataloader_kwargs(cfg, device, shuffle=False),
        )
        if cfg.get("skip_phase2", False):
            train_loader = fullseq_loader
            val_loader = fullseq_loader
            print("Phase 2 disabled: using full-sequence training only")
        else:
            # Two-phase training on whole clips (MSE warm-up -> geometry losses).
            # Train on the (speed-)augmented clips at batch_size 1 (variable clip
            # lengths cannot be batched); validate on the canonical clip.
            train_loader = DataLoader(
                CustomDataset(augmented),
                batch_size=1,
                **_dataloader_kwargs(cfg, device, shuffle=True),
            )
            val_loader = fullseq_loader
            print(f"Phase 2 full-sequence: {len(augmented)} clips")

        pca_basis = _maybe_load_pca_basis(act, cfg)
        model = _make_model(act, input_size, output_size, device, cfg, pca_basis)

        os.makedirs(TRAINED_MODELS_DIR, exist_ok=True)
        model_path = os.path.join(TRAINED_MODELS_DIR, f"best_model_{act}.pth")
        _safe_load_state_dict(model, model_path, device)
        model = model.to(device)

        optimizer_lr = cfg.get("phase1_lr", 1e-3) if cfg.get("skip_phase2", False) else cfg.get("phase2_lr", 1e-4)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=optimizer_lr,
            weight_decay=cfg.get("weight_decay", 1e-4),
        )

        eval_anim = samples[0]
        geom = get_geometry_data_for_animation(eval_anim, device, base_npy_path)
        faces_t, rest_t, n_v, init_vol, L, edges, rel = geom

        train_evaluate(
            model, train_loader, val_loader, cfg["num_epochs"],
            nn.MSELoss(), optimizer, model_path, eval_anim, device,
            full_seq_loader=fullseq_loader,
            warmup_epochs=cfg["warmup_epochs"],
            action_config=cfg,
            faces_tensor=faces_t, rest_pose_tensor=rest_t, L=L,
            num_vertices=n_v, initial_volume=init_vol,
            edges=edges, rest_edge_lengths=rel,
            make_file_fn=makeFile,
        )

    # --- Categories training ---
    if is_categories or (is_all and not is_per_action):
        cfg = flatten_for_trainer(run_config, "Categories")
        _setup_logging("Categories")
        print(f"\n{'='*70}\n  Training: Categories\n{'='*70}")

        cat_animations = []
        for act in all_actions:
            samples = all_animations.get(act, [])
            if not samples:
                print(f"  [SKIP] No data for '{act}' - cannot build categories")
                continue
            anim = samples[0]
            cat_anim = AnimationCategory(
                anim.bones_matrices, anim.mesh_data, anim.Avg_mesh,
                category_vectors[act], anim.character_name, anim.action_name,
                rest_pose=anim.rest_pose,
            )
            cat_animations.append(cat_anim)

        if cfg.get("use_speed_augmentation", True):
            speed_factors = tuple(cfg.get("speed_factors", (0.8, 1.2)))
            augmented = augment_speed_variants_category(cat_animations, speed_factors)
            print(f"Augmentation: {len(cat_animations)} -> {len(augmented)} clips")
        else:
            augmented = list(cat_animations)
            print(f"Augmentation disabled: {len(cat_animations)} clips")

        fullseq_loader = DataLoader(
            CustomDataset(cat_animations),
            batch_size=1,
            **_dataloader_kwargs(cfg, device, shuffle=False),
        )
        if cfg.get("skip_phase2", False):
            train_loader = fullseq_loader
            val_loader = fullseq_loader
            print("Phase 2 disabled: using full-sequence training only")
        else:
            # Two-phase training on whole clips (MSE warm-up -> geometry losses).
            train_loader = DataLoader(
                CustomDataset(augmented),
                batch_size=1,
                **_dataloader_kwargs(cfg, device, shuffle=True),
            )
            val_loader = fullseq_loader
            print(f"Phase 2 full-sequence: {len(augmented)} clips")

        pca_basis = _maybe_load_pca_basis("Categories", cfg)
        model = _make_model("Categories", input_size, output_size, device, cfg, pca_basis)

        os.makedirs(TRAINED_MODELS_DIR, exist_ok=True)
        model_path = os.path.join(TRAINED_MODELS_DIR, "best_model_Categories.pth")
        _safe_load_state_dict(model, model_path, device)
        model = model.to(device)

        optimizer_lr = cfg.get("phase1_lr", 1e-3) if cfg.get("skip_phase2", False) else cfg.get("phase2_lr", 1e-4)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=optimizer_lr,
            weight_decay=cfg.get("weight_decay", 1e-4),
        )

        geometry_per_action = {}
        for sample in cat_animations:
            geometry_per_action[sample.action_name] = get_geometry_data_for_animation(
                sample, device, base_npy_path,
            )

        train_evaluate(
            model, train_loader, val_loader, cfg["num_epochs"],
            nn.MSELoss(), optimizer, model_path, cat_animations[0], device,
            geometry_per_action=geometry_per_action,
            full_seq_loader=fullseq_loader,
            warmup_epochs=cfg["warmup_epochs"],
            action_config=cfg,
            output_label="Categories",
            make_file_fn=makeFile,
        )


# Subcommand: evaluate

def cmd_evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _print_device_info(device)

    all_animations = load_animations_from_folders(BASE_NPY_PATH, device)
    actions = ALL_ACTIONS if args.action is None else [args.action]

    for act in actions:
        model_path = os.path.join(SUBMITTED_CHECKPOINTS_DIR, f"best_model_{act}.pth")
        if not os.path.exists(model_path):
            print(f"[SKIP] {model_path} not found")
            continue

        model = load_checkpoint(model_path, device)
        model.eval()

        samples = all_animations.get(act, [])
        if not samples:
            print(f"  [SKIP] No animation data for '{act}' - cannot evaluate")
            continue
        eval_loader = DataLoader(CustomDataset(samples[:1]), 1, shuffle=False)
        geom = get_geometry_data_for_animation(samples[0], device, BASE_NPY_PATH)
        faces_t, rest_t, n_v, init_vol, L, edges, rel = geom

        from training.trainer import evaluate_epoch
        result = evaluate_epoch(
            model, eval_loader, nn.MSELoss(), device,
            faces_tensor=faces_t, rest_pose_tensor=rest_t, L=L,
            num_vertices=n_v, initial_volume=init_vol,
            edges=edges, rest_edge_lengths=rel,
            vol_weight=0.01, curv_weight=0.01, edge_weight=0.02,
            mode="taketime",
        )
        print(f"\n{act}: DistPer={result['disperglobal']:.2f}%  "
              f"MSE={result['mse']:.6f}  Vol={result['volume']:.6f}  "
              f"Curv={result['curv']:.6f}  Edge={result['edge']:.6f}")


# Subcommand: compute-pca

def cmd_compute_pca(args):
    from pca.compute_pca_basis import compute_pca_for_action, compute_pca_categories, main as pca_main
    # Delegate to the PCA module's own argument parsing
    sys.argv = ["compute_pca_basis"]
    if args.action:
        sys.argv.append(args.action)
    if args.n_components:
        sys.argv.extend(["--n_components", str(args.n_components)])
    pca_main()


# Subcommand: train-evaluate

def cmd_train_evaluate(args):
    """Train then evaluate in sequence."""
    print(f"\n{'='*70}\n  Phase 1: Training\n{'='*70}")
    cmd_train(args)
    print(f"\n{'='*70}\n  Phase 2: Evaluation\n{'='*70}")
    cmd_evaluate(args)


# Subcommand: synthesis

def cmd_synthesis(args):
    """Load all per-action models and run cross-action motion blending."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _print_device_info(device)

    all_animations = load_animations_from_folders(BASE_NPY_PATH, device)

    models = {}
    eval_loaders = {}
    for act in ALL_ACTIONS:
        model_path = os.path.join(SUBMITTED_CHECKPOINTS_DIR, f"best_model_{act}.pth")
        if not os.path.exists(model_path):
            print(f"[SKIP] {model_path} not found - cannot run synthesis")
            return
        model = load_checkpoint(model_path, device)
        models[act] = model

        samples = all_animations.get(act, [])
        if not samples:
            print(f"[SKIP] No data for '{act}' - cannot run synthesis")
            return
        eval_loaders[act] = DataLoader(CustomDataset(samples[:1]), 1, shuffle=False)

    print(f"\nRunning cross-action synthesis...")
    synthesis(
        models["Walk"], models["Jump"], models["Turn"], models["LookOverShoulder"],
        eval_loaders["Walk"], eval_loaders["Jump"],
        eval_loaders["Turn"], eval_loaders["LookOverShoulder"],
        device,
    )
    print("Synthesis complete.")

    # Categories synthesis
    cat_model_path = os.path.join(SUBMITTED_CHECKPOINTS_DIR, "best_model_Categories.pth")
    if os.path.exists(cat_model_path):
        cat_model = load_checkpoint(cat_model_path, device)

        cat_animations = []
        for act in ALL_ACTIONS:
            samples = all_animations.get(act, [])
            if not samples:
                print(f"  [SKIP] No data for '{act}' - skipping categories synthesis")
                continue
            anim = samples[0]
            cat_anim = AnimationCategory(
                anim.bones_matrices, anim.mesh_data, anim.Avg_mesh,
                CATEGORY_VECTORS[act], anim.character_name, anim.action_name,
                rest_pose=anim.rest_pose,
            )
            cat_animations.append(cat_anim)
        cat_loader = DataLoader(CustomDataset(cat_animations[:1]), 1, shuffle=False)
        CategoriesSynthesis(cat_model, cat_loader, device)
        print("Categories synthesis complete.")


# Argument parser

def build_parser():
    parser = argparse.ArgumentParser(
        description="Motion Synthesis - training, evaluation, and export",
    )
    sub = parser.add_subparsers(dest="command")

    # train
    p_train = sub.add_parser("train", help="Train per-action or Categories model")
    p_train.add_argument("action", nargs="?", default=None,
                         help="Walk / Jump / Turn / LookOverShoulder / Categories / per-action / all")
    p_train.add_argument("--version", choices=_VERSION_CHOICES, default=None,
                         help="Training preset (lstm_attn_pca = deployed full-sequence Phase-2 schedule)")
    p_train.add_argument("--config", default=None,
                         help="Custom YAML config to merge over the default/preset")

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate a trained model")
    p_eval.add_argument("action", nargs="?", default=None,
                        help="Action name or omit for all")

    # compute-pca
    p_pca = sub.add_parser("compute-pca", help="Compute PCA basis for decoder subspace")
    p_pca.add_argument("action", nargs="?", default=None)
    p_pca.add_argument("--n_components", type=int, default=64)

    # train-evaluate
    p_te = sub.add_parser("train-evaluate", help="Train then evaluate in sequence")
    p_te.add_argument("action", nargs="?", default=None,
                      help="Walk / Jump / Turn / LookOverShoulder / Categories / per-action / all")
    p_te.add_argument("--version", choices=_VERSION_CHOICES, default=None,
                      help="Training preset (lstm_attn_pca = deployed full-sequence Phase-2 schedule)")
    p_te.add_argument("--config", default=None,
                      help="Custom YAML config to merge over the default/preset during training")

    # synthesis
    sub.add_parser("synthesis", help="Cross-action motion blending (synthesis)")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    dispatch = {
        "train": cmd_train,
        "evaluate": cmd_evaluate,
        "compute-pca": cmd_compute_pca,
        "train-evaluate": cmd_train_evaluate,
        "synthesis": cmd_synthesis,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
