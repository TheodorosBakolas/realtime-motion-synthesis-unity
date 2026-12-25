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
import contextlib
import copy
import datetime
import os
import random
import sys
import traceback

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config_loader import VERSION_PRESETS, flatten_for_trainer, load_config
from data.actions import ACTIONS, CATEGORY_VECTORS
from data.datasets import CustomDataset
from data.loading import get_geometry_data_for_animation, load_animations_from_folders
from models import MotionSynthesisModel, load_checkpoint
from training.augmentation import augment_speed_variants
from training.epochs import LossWeights, evaluate_epoch
from training.trainer import Trainer

# Configuration
BASE_NPY_PATH = "npy_files/Paladin"
# Deployed checkpoints (read-only): evaluate / export / synthesis load from here.
SUBMITTED_CHECKPOINTS_DIR = "lstm_attn_pca_model/checkpoints"
# `train` writes new checkpoints here to avoid overwriting the deployed ones.
TRAINED_MODELS_DIR = "trained_models"


# Helpers

class _Tee:
    """Writes to several files at once. In everything else it acts like the first one."""

    def __init__(self, *files):
        self.files = files

    def __getattr__(self, name):
        # torch.compile, for example, asks whether the output is a terminal.
        return getattr(self.files[0], name)

    def write(self, text):
        for file in self.files:
            file.write(text)
            file.flush()

    def flush(self):
        for file in self.files:
            file.flush()


@contextlib.contextmanager
def _log_to(path):
    """Everything printed inside also goes to the log file, with the error if there is one."""
    with open(path, "a", encoding="utf-8") as log, \
            contextlib.redirect_stdout(_Tee(sys.stdout, log)), \
            contextlib.redirect_stderr(_Tee(sys.stderr, log)):
        print(f"\n{'='*70}\n  New run: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n{'='*70}")
        print(f"Logging to {path}")
        try:
            yield
        except BaseException:
            traceback.print_exc(file=log)
            raise


def _print_device_info(device):
    print(f"Device: {device}")
    print(f"Torch: {torch.__version__}")
    print(f"CUDA build: {torch.version.cuda}")
    print(f"cuDNN: {torch.backends.cudnn.version()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")


def _category_vectors(actions):
    """Category vector of each action listed in the config file."""
    size = 1 + max(action["category_index"] for action in actions)
    vectors = {}
    for action in actions:
        vector = [0.0] * size
        vector[action["category_index"]] = 1.0
        vectors[action["name"]] = vector
    return vectors


def _loader(clips, shuffle=False):
    """Gives one clip at a time, because clips have different lengths."""
    return DataLoader(CustomDataset(clips), batch_size=1, shuffle=shuffle)


def _load_pca_basis(name, pca_basis_dir):
    """Load the PCA basis that compute-pca saved for an action or for Categories."""
    path = os.path.join(pca_basis_dir, f"pca_{name}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No PCA basis at {path}. Run 'python main.py compute-pca' first.")
    with np.load(path) as data:
        basis = dict(data)
    captured = basis["explained_variance_ratio"].sum() * 100
    print(f"[PCA] Loaded {path}: K={len(basis['V_pca'])}, cumulative variance={captured:.2f}%")
    return basis


def _make_model(clip, device, cfg, pca_basis, category_size=None):
    """Build an untrained model that fits the size of a clip."""
    return MotionSynthesisModel(
        input_size=clip.bones_matrices.size(1),
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        output_size=clip.mesh_data.size(1),
        pca_basis=pca_basis,
        device=device,
        category_size=category_size,
        fc_hidden=cfg["fc_hidden"],
        proj_dim=cfg["proj_dim"],
        encoder_dropout=cfg["encoder_dropout"],
        first_pose_dropout=cfg["first_pose_dropout"],
    )


def _continue_from_checkpoint(model, path, device):
    """Start from the model of an earlier training, if there is one that fits."""
    if not os.path.exists(path):
        print(f"  No checkpoint at {path}, using fresh weights.")
        return
    state = torch.load(path, map_location=device, weights_only=True)
    # Compare first: load_state_dict fills the layers that fit before it reports the others.
    if _shapes(state) != _shapes(model.state_dict()):
        print(f"  {path} was trained with other settings, using fresh weights.")
        return
    model.load_state_dict(state)
    print(f"  Continuing from {path}")


def _shapes(state):
    return {name: tuple(value.shape) for name, value in state.items()}


def _names_to_run(choice, actions):
    """The models meant by the command line: one, one per action, or those plus Categories."""
    if choice is None or choice == "all":
        return [*actions, "Categories"]
    if choice == "per-action":
        return actions
    return [choice]


def _category_clips(all_animations, category_vectors):
    """One clip per action, each with its category vector."""
    clips = []
    for action, vector in category_vectors.items():
        if not all_animations.get(action):
            print(f"  [SKIP] No data for '{action}'")
            continue
        clip = copy.copy(all_animations[action][0])
        clip.category_vector = vector
        clips.append(clip)
    return clips


def makeFile(data, name):
    """Save a numpy array to npy_files/Paladin/ (matches original path structure)."""
    path = os.path.join("npy_files", "Paladin", name + ".npy")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, data)
    print(f"Saved {path}")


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
            model.eval()
            latents[action] = model.encode(*clips[action].model_input(device))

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


def CategoriesSynthesis(model, clip, device):
    """Give the Categories model one clip and save its version as "Walk"."""
    model.eval()
    category = torch.tensor([CATEGORY_VECTORS["Walk"]], device=device)
    with torch.no_grad():
        output = model(*clip.model_input(device), category)
    makeFile(output.squeeze(0).cpu().numpy(), "Categories")


# Subcommand: train

def _set_seed(seed):
    """Start every random choice of a training from the same point."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds the GPU


def _train_model(name, clips, cfg, device, base_npy_path):
    """Train one model on ``clips``: those of one action, or one of every action."""
    _set_seed(cfg["seed"])
    print(f"\n{'='*70}\n  Training: {name}\n{'='*70}")

    is_categories = clips[0].category_vector is not None
    original_clips = clips if is_categories else clips[:1]
    if cfg["use_speed_augmentation"]:
        train_clips = augment_speed_variants(clips, cfg["speed_factors"])
        print(f"Augmentation: {len(clips)} -> {len(train_clips)} clips")
    else:
        train_clips = clips
        print(f"Augmentation disabled: {len(clips)} clips")

    model = _make_model(clips[0], device, cfg, _load_pca_basis(name, cfg["pca_basis_dir"]),
                        category_size=cfg["category_size"] if is_categories else None)
    os.makedirs(TRAINED_MODELS_DIR, exist_ok=True)
    model_path = os.path.join(TRAINED_MODELS_DIR, f"best_model_{name}.pth")
    _continue_from_checkpoint(model, model_path, device)

    geometry = {clip.action_name: get_geometry_data_for_animation(clip, device, base_npy_path)
                for clip in original_clips}
    character = clips[0].character_name
    training_output, evaluation_output = Trainer(
        model.to(device),
        _loader(train_clips, shuffle=True),
        _loader(original_clips),
        geometry if is_categories else geometry[name],
        cfg, device, model_path, action_name=name, character_name=character,
    ).run()
    if training_output is not None:
        makeFile(training_output.cpu().numpy(), f"{character}_{name}_training")
        makeFile(evaluation_output.cpu().numpy(), f"{character}_{name}_evaluation")


def cmd_train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    _print_device_info(device)

    config = load_config(args.version, args.config)
    # Off by default, so that runs can be repeated exactly.
    use_tf32 = config["training"]["gpu"]["tf32"]
    torch.backends.cuda.matmul.allow_tf32 = use_tf32
    torch.backends.cudnn.allow_tf32 = use_tf32
    if use_tf32:
        print("[speed] TF32 matmuls enabled (metric-compatible, not bitwise FP32)")

    base_npy_path = config["character"]["data_path"]
    all_animations = load_animations_from_folders(base_npy_path, device)
    if not all_animations:
        print(f"ERROR: No animation data found in {base_npy_path}. "
              "Each sub-folder needs *bone_transforms*.npy and *deformed_vertices*.npy.")
        return

    category_vectors = _category_vectors(config["actions"])
    for name in _names_to_run(args.action, list(category_vectors)):
        if name == "Categories":
            clips = _category_clips(all_animations, category_vectors)
        else:
            clips = all_animations.get(name, [])
        if not clips:
            print(f"  [SKIP] No animation data found for '{name}'. "
                  f"Available actions: {list(all_animations)}")
            continue
        with _log_to(f"train_{name}.log"):
            _train_model(name, clips, flatten_for_trainer(config, name), device, base_npy_path)


# Subcommand: evaluate

def cmd_evaluate(args, checkpoints_dir=SUBMITTED_CHECKPOINTS_DIR):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _print_device_info(device)

    all_animations = load_animations_from_folders(BASE_NPY_PATH, device)
    for act in _names_to_run(args.action, ACTIONS):
        model_path = os.path.join(checkpoints_dir, f"best_model_{act}.pth")
        if not os.path.exists(model_path):
            print(f"[SKIP] {model_path} not found")
            continue

        is_categories = act == "Categories"
        if is_categories:
            clips = _category_clips(all_animations, CATEGORY_VECTORS)
        else:
            clips = all_animations.get(act, [])[:1]
        if not clips:
            print(f"  [SKIP] No animation data for '{act}' - cannot evaluate")
            continue

        geometry = {clip.action_name: get_geometry_data_for_animation(clip, device, BASE_NPY_PATH)
                    for clip in clips}
        result = evaluate_epoch(
            load_checkpoint(model_path, device),
            _loader(clips), nn.MSELoss(), device,
            geometry if is_categories else geometry[act],
            LossWeights(volume=0.01, curvature=0.01, edge=0.02),
            print_time=True,
        )
        label = f"{act} (average of {len(clips)} clips)" if is_categories else act
        print(f"\n{label}: DistPer={result['disperglobal']:.2f}%  "
              f"MSE={result['mse']:.6f}  Vol={result['volume']:.6f}  "
              f"Curv={result['curv']:.6f}  Edge={result['edge']:.6f}")


# Subcommand: compute-pca

def cmd_compute_pca(args):
    from pca.compute_pca_basis import compute_bases  # only this command needs scikit-learn
    compute_bases(args.action, args.n_components)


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
    for act in ACTIONS:
        model_path = os.path.join(SUBMITTED_CHECKPOINTS_DIR, f"best_model_{act}.pth")
        if not os.path.exists(model_path):
            print(f"[SKIP] {model_path} not found - cannot run synthesis")
            return
        if not all_animations.get(act):
            print(f"[SKIP] No data for '{act}' - cannot run synthesis")
            return
        models[act] = load_checkpoint(model_path, device)

    print("\nRunning cross-action synthesis...")
    synthesis(models, {act: all_animations[act][0] for act in ACTIONS}, device)
    print("Synthesis complete.")

    categories_path = os.path.join(SUBMITTED_CHECKPOINTS_DIR, "best_model_Categories.pth")
    if os.path.exists(categories_path):
        CategoriesSynthesis(load_checkpoint(categories_path, device),
                            all_animations[ACTIONS[0]][0], device)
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
    p_train.add_argument("--version", choices=sorted(VERSION_PRESETS), default=None,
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
    p_te.add_argument("--version", choices=sorted(VERSION_PRESETS), default=None,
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
