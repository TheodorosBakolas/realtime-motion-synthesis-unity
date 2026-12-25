#!/usr/bin/env python
"""CLI entry point for motion-synthesis training, evaluation, and export.

Usage::

    python main.py train Walk
    python main.py train all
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
import random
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

def loop_to_length(x, target_len):
    """Repeat a (B, T, F) sequence until it has target_len frames.

    Repeating keeps the movement at its own pace; stretching would change it.
    """
    frames = torch.arange(target_len, device=x.device) % x.size(1)
    return x[:, frames]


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


def clip_latent(model, bone_matrices, first_pose):
    """The numbers a model's decoder works on, for one clip: (B, T, 2H)."""
    encoded, _ = model.encoder(bone_matrices)
    first = model.encoder_firstPose(first_pose).unsqueeze(1).expand(-1, encoded.size(1), -1)
    return model.attention(encoded, first)


def decode_blend(model, latent_a, latent_b, share_b):
    """Mix two clips, with share_b between 0 (only a) and 1 (only b) -> (T, V*3)."""
    length = max(latent_a.size(1), latent_b.size(1))
    blended = slerp(loop_to_length(latent_a, length), loop_to_length(latent_b, length), share_b)
    return (model.decoder(blended) + model.decoder.rest_pose).squeeze(0)


def synthesis(models, clips, device):
    """Blend pairs of clips and save the new movements.

    models and clips are dicts with the action names as keys. A file name such as
    synthesis_Walk_Jump_30_70 means: decoded by the Walk model, 30% Walk and 70% Jump.
    Without numbers, both clips count equally.
    """
    latents = {}
    with torch.no_grad():
        for action, model in models.items():
            model.set_evaluation_mode()
            bone_matrices, first_pose, _, _ = next(iter(clips[action]))
            latents[action] = clip_latent(model, bone_matrices.to(device), first_pose.to(device))

        def blend_and_save(decoder, a, b, name, percent_b=50):
            out = decode_blend(models[decoder], latents[a], latents[b], percent_b / 100)
            makeFile(out.cpu().numpy(), name)

        for a, b in (("Walk", "Jump"), ("Jump", "Walk")):
            blend_and_save(a, a, b, f"synthesis_{a}_{b}")
            for percent_a in (20, 30, 40, 60, 70, 80):
                percent_b = 100 - percent_a
                blend_and_save(a, a, b, f"synthesis_{a}_{b}_{percent_a}_{percent_b}", percent_b)

        for a, b in (("Turn", "Walk"), ("Walk", "Turn"),
                     ("LookOverShoulder", "Walk"), ("Walk", "LookOverShoulder")):
            blend_and_save(a, a, b, f"synthesis_{a}_{b}")

        # Walk and Jump, decoded by a model that has seen neither.
        blend_and_save("LookOverShoulder", "Walk", "Jump", "synthesis_Walk&Jump_LookOverShoulder")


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

def _set_seed(seed):
    """Start every random choice of a training from the same point."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds the GPU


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
        _set_seed(cfg["seed"])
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
        _set_seed(cfg["seed"])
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

def _category_clips(all_animations):
    """One clip per action, each with its category vector."""
    clips = []
    for act in ALL_ACTIONS:
        samples = all_animations.get(act, [])
        if not samples:
            print(f"  [SKIP] No data for '{act}'")
            continue
        anim = samples[0]
        clips.append(AnimationCategory(
            anim.bones_matrices, anim.mesh_data, anim.Avg_mesh,
            CATEGORY_VECTORS[act], anim.character_name, anim.action_name,
            rest_pose=anim.rest_pose,
        ))
    return clips


def cmd_evaluate(args, checkpoints_dir=SUBMITTED_CHECKPOINTS_DIR):
    from training.trainer import evaluate_epoch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _print_device_info(device)

    all_animations = load_animations_from_folders(BASE_NPY_PATH, device)
    if args.action is None or args.action == "all":
        actions = ALL_ACTIONS + ["Categories"]
    elif args.action == "per-action":
        actions = ALL_ACTIONS
    else:
        actions = [args.action]

    for act in actions:
        model_path = os.path.join(checkpoints_dir, f"best_model_{act}.pth")
        if not os.path.exists(model_path):
            print(f"[SKIP] {model_path} not found")
            continue

        is_categories = act == "Categories"
        clips = _category_clips(all_animations) if is_categories else all_animations.get(act, [])[:1]
        if not clips:
            print(f"  [SKIP] No animation data for '{act}' - cannot evaluate")
            continue

        model = load_checkpoint(model_path, device)
        model.eval()

        geometry = {clip.action_name: get_geometry_data_for_animation(clip, device, BASE_NPY_PATH)
                    for clip in clips}
        if is_categories:
            geometry_args = {"geometry_per_action": geometry}
        else:
            faces_t, rest_t, n_v, init_vol, L, edges, rel = geometry[act]
            geometry_args = dict(
                faces_tensor=faces_t, rest_pose_tensor=rest_t, L=L,
                num_vertices=n_v, initial_volume=init_vol,
                edges=edges, rest_edge_lengths=rel,
            )

        result = evaluate_epoch(
            model, DataLoader(CustomDataset(clips), 1, shuffle=False), nn.MSELoss(), device,
            vol_weight=0.01, curv_weight=0.01, edge_weight=0.02,
            mode="taketime", **geometry_args,
        )
        label = f"{act} (average of {len(clips)} clips)" if is_categories else act
        print(f"\n{label}: DistPer={result['disperglobal']:.2f}%  "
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
    """Train, then evaluate the models that were just trained."""
    print(f"\n{'='*70}\n  Phase 1: Training\n{'='*70}")
    cmd_train(args)
    print(f"\n{'='*70}\n  Phase 2: Evaluation\n{'='*70}")
    cmd_evaluate(args, TRAINED_MODELS_DIR)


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
    synthesis(models, eval_loaders, device)
    print("Synthesis complete.")

    # Categories synthesis
    cat_model_path = os.path.join(SUBMITTED_CHECKPOINTS_DIR, "best_model_Categories.pth")
    if os.path.exists(cat_model_path):
        cat_model = load_checkpoint(cat_model_path, device)

        cat_animations = _category_clips(all_animations)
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
                        help="Walk / Jump / Turn / LookOverShoulder / Categories / per-action / all")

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
