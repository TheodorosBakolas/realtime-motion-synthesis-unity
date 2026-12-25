"""Trains one model in two phases and keeps the best version of it.

Phase 1 (the warm-up) learns where the vertices belong, using only the MSE. Phase 2 adds the
geometry losses, whose weights grow slowly. If phase 2 costs too much accuracy, the model
of phase 1 is kept.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from training.epochs import LossWeights, evaluate_epoch, train_epoch
from training.logger import (
    TrainingLogger,
    describe_per_action_mse,
    for_log,
    log_run,
    per_action_mse,
    per_vertex_l2,
)

LINE = "=" * 70


@dataclass(frozen=True)
class Phase:
    """The settings of one training phase."""

    number: int
    clips: DataLoader
    weights: LossWeights
    max_epochs: int
    lr: float
    weight_decay: float
    patience: int                       # stop after this many epochs without a better model
    scheduler_patience: int
    scheduler_factor: float
    min_lr: float
    scheduler_interval: int = 1         # the scheduler looks at every n-th epoch
    ramp_epochs: int = 0                # the geometry weights grow for this many epochs
    target_distper: float | None = None  # stop once the error is this small
    target_min_epoch: int = 0

    def weights_in(self, epoch):
        if self.ramp_epochs <= 0:
            return self.weights
        return self.weights.with_geometry_share(min(1.0, epoch / self.ramp_epochs))


@dataclass
class BestModel:
    """The best model of a phase and the epoch it comes from, counted as in the epoch log."""

    epoch: int
    metrics: dict
    state: dict
    training_output: torch.Tensor | None = None


class Trainer:
    """Trains one model with the settings from ``config_loader.flatten_for_trainer``.

    ``train_clips`` holds the clips for phase 2, with their speed variants. ``original_clips``
    is used for phase 1 and to measure the model. ``geometry`` is the MeshGeometry of the
    action, or for the Categories model a dict from action name to MeshGeometry. The best
    model is saved in ``model_path``.
    """

    def __init__(self, model, train_clips, original_clips, geometry, cfg, device, model_path, *,
                 action_name, character_name):
        check_params(model, device)
        self.model = _compiled(model) if cfg["use_torch_compile"] else model
        self.train_clips = train_clips
        self.original_clips = original_clips
        self.geometry = geometry
        self.cfg = cfg
        self.device = device
        self.model_path = model_path
        self.name = f"{action_name} ({character_name})"
        self.criterion = nn.MSELoss()
        self.use_amp = cfg["use_amp"] and "cuda" in str(device)
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None
        self.logger = TrainingLogger(cfg["training_history_dir"], cfg["loss_plots_dir"],
                                     action_name, character_name, version=cfg["version"])
        os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)

    def run(self):
        """Train, save the best model and report on it.

        Returns the meshes of the best model: from its last training clip, and for all
        original clips.
        """
        print(f"Starting training: {self.name}")
        phases = [self._phase1()]
        phase1 = best = self._train_phase(phases[0])
        phase1_epochs = len(self.logger.epochs)
        self._save(phase1)
        if self.cfg["skip_phase2"]:
            print("  Phase 2 is switched off, so the phase 1 model is the result.")
        else:
            phases.append(self._phase2())
            phase2 = self._train_phase(phases[1])
            if is_worth_it(phase1.metrics, phase2.metrics, self.cfg["distper_tolerance"]):
                best = phase2

        self._load(best)
        self._save(best)
        final = self._evaluate(phases[-1].weights)
        plots = self.logger.write_plots(phase_boundary=phase1_epochs)
        self._report(best, final, phase1, plots)
        return best.training_output, final["predicted"]

    # The two phases

    def _phase1(self):
        cfg = self.cfg
        return Phase(
            number=1,
            clips=self.original_clips,
            weights=LossWeights(cfg["phase1_mse_weight"], cfg["phase1_vol_weight"],
                                cfg["phase1_curv_weight"], cfg["phase1_edge_weight"]),
            max_epochs=cfg["warmup_epochs"],
            lr=cfg["phase1_lr"],
            weight_decay=cfg["phase1_weight_decay"],
            patience=cfg["warmup_patience"],
            scheduler_patience=cfg["warmup_scheduler_patience"],
            scheduler_factor=cfg["warmup_scheduler_factor"],
            min_lr=cfg["warmup_min_lr"],
            target_distper=cfg["warmup_target_distper"],
            target_min_epoch=cfg["warmup_target_min_epoch"],
        )

    def _phase2(self):
        cfg = self.cfg
        return Phase(
            number=2,
            clips=self.train_clips,
            weights=LossWeights(1.0, cfg["phase2_vol_weight"],
                                cfg["phase2_curv_weight"], cfg["phase2_edge_weight"]),
            max_epochs=cfg["num_epochs"],
            lr=cfg["phase2_lr"],
            weight_decay=cfg["phase2_weight_decay"],
            patience=cfg["patience"],
            scheduler_patience=cfg["scheduler_patience"],
            scheduler_factor=cfg["scheduler_factor"],
            min_lr=cfg["min_lr"],
            scheduler_interval=cfg["fs_eval_interval"],
            ramp_epochs=cfg["geom_ramp_epochs"],
        )

    def _train_phase(self, phase):
        """Train until the phase is over and return its best model, which is loaded again."""
        print(f"\n{LINE}\n  PHASE {phase.number}: at most {phase.max_epochs} epochs, "
              f"learning rate {phase.lr:.1e}, {phase.weights}\n{LINE}")
        optimizer = torch.optim.Adam(self.model.parameters(), lr=phase.lr,
                                     weight_decay=phase.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=phase.scheduler_factor, patience=phase.scheduler_patience,
            min_lr=phase.min_lr)
        best = None
        epochs_without_progress = 0
        start = time.time()

        for epoch in range(phase.max_epochs):
            train = self._train(phase, epoch, optimizer)
            # Always with the full weights: the training totals grow with the ramp, so they
            # can't be compared between epochs.
            evaluation = self._evaluate(phase.weights)
            lr = optimizer.param_groups[0]["lr"]
            self.logger.log_epoch(phase=phase.number, lr=lr, train_metrics=train,
                                  eval_metrics=evaluation)
            is_last = epoch == phase.max_epochs - 1
            if epoch % 100 == 0 or is_last:
                _print_progress(phase, epoch + 1, train, evaluation, lr, time.time() - start)

            if best is None or evaluation["total"] < best.metrics["total"]:
                best = self._snapshot(evaluation, train["predicted"])
                epochs_without_progress = 0
                if phase.number == 2:
                    self._save(best)
            else:
                epochs_without_progress += 1

            if self.cfg["use_scheduler"] and (epoch % phase.scheduler_interval == 0 or is_last):
                scheduler.step(evaluation["total"])
            if self.cfg["use_early_stopping"]:
                reason = _reason_to_stop(phase, epoch, evaluation, epochs_without_progress)
                if reason:
                    print(f"  Stopped after epoch {epoch + 1}: {reason}")
                    break

        if best is None:  # a phase without epochs leaves the model as it is
            best = self._snapshot(self._evaluate(phase.weights))
        self._load(best)
        return best

    def _train(self, phase, epoch, optimizer):
        return train_epoch(
            self.model, phase.clips, self.criterion, optimizer, self.device, self.geometry,
            phase.weights_in(epoch),
            bone_noise_sigma=self.cfg["bone_noise_sigma"],
            scaler=self.scaler,
            grad_clip_norm=self.cfg["grad_clip_max_norm"],
            geometry_in_gradient=self.cfg["geometry_in_gradient"],
        )

    def _evaluate(self, weights):
        return evaluate_epoch(self.model, self.original_clips, self.criterion, self.device,
                              self.geometry, weights, use_amp=self.use_amp)

    # The best model, in memory and on disk

    def _snapshot(self, metrics, training_output=None):
        state = {name: value.clone() for name, value in unwrapped(self.model).state_dict().items()}
        metrics = {name: value for name, value in metrics.items() if name != "predicted"}
        return BestModel(len(self.logger.epochs), metrics, state, training_output)

    def _load(self, best):
        unwrapped(self.model).load_state_dict(best.state)

    def _save(self, best):
        """Replace the saved model in one step, so a stopped training never leaves half a file."""
        temp_path = self.model_path + ".tmp"
        torch.save(best.state, temp_path)
        for _ in range(5):
            try:
                os.replace(temp_path, self.model_path)
                return
            except PermissionError:  # Windows: another program is reading the file
                time.sleep(0.1)
        print(f"[WARN] {self.model_path} is in use. The new model is in {temp_path} for now.")

    # The result

    def _report(self, best, final, phase1, plots):
        """Print the result and add it to the history of all runs."""
        num_params = unwrapped(self.model).count_parameters()
        num_epochs = len(self.logger.epochs)
        history_file = self.cfg["training_history_file"]
        last_train, last_eval = self.logger.epochs[-1] if self.logger.epochs else ({}, {})

        print(f"\n{LINE}\n  RESULT: {self.name}\n{LINE}")
        print(f"  Best epoch:       {best.epoch} of {num_epochs} (both phases together)")
        print(f"  DistPer Global:   {final['disperglobal']:.2f}%  "
              f"(after phase 1: {phase1.metrics['disperglobal']:.2f}%)")
        print(f"  DistPer/frame:    {final['disperperframemean']:.2f}%")
        print(f"  MSE:              {final['mse']:.6f}")
        print(f"  Per-vertex L2:    {per_vertex_l2(final['mse']):.6f}  "
              f"(largest: {final['max_vertex_l2']:.6f})")
        for title, name in (("Volume loss:", "volume"), ("Curvature loss:", "curv"),
                            ("Edge loss:", "edge")):
            print(f"  {title:<17} {final[name]:.6f}  (after phase 1: {phase1.metrics[name]:.6f})")
        if per_action_mse(final):
            print(f"  Per-action MSE:   {describe_per_action_mse(final)}")
        print(f"  Parameters:       {num_params:,}")
        print(f"  Model:            {self.model_path}")
        print(f"  Epoch log:        {self.logger.epoch_log_path}")
        print(f"  Loss plots:       {len(plots)} in {self.logger.plots_dir}")
        print(f"  Summary added to: {history_file}\n{LINE}\n")

        log_run(history_file, {
            "action": self.logger.action_name,
            "character": self.logger.character_name,
            "version": self.logger.version,
            "num_params": num_params,
            "num_epochs": num_epochs,
            "best_epoch": best.epoch,
            "best_eval": {
                **for_log(final),
                "per_vertex_l2": per_vertex_l2(final["mse"]),
                "max_vertex_l2": final["max_vertex_l2"],
                **per_action_mse(final),
            },
            "phase1_eval": for_log(phase1.metrics),
            "last_train": last_train,
            "last_eval": last_eval,
            "epoch_log_file": self.logger.epoch_log_path,
            "loss_plot_files": plots,
            "settings": self.cfg,
        })


def is_worth_it(phase1, phase2, tolerance):
    """Whether the metrics of phase 2 justify keeping its model.

    A better position error always does. A slightly worse one (within ``tolerance``
    percentage points) does if the mesh kept its shape better.
    """
    loss = phase2["disperglobal"] - phase1["disperglobal"]
    if loss <= 0:
        return True
    change = f"  Phase 2 made DistPer {loss:.2f} points worse"
    if loss > tolerance:
        print(f"{change}, more than the {tolerance:.1f} allowed: keeping the phase 1 model.")
        return False
    gains = [f"{name} {phase1[name]:.4f} -> {phase2[name]:.4f}"
             for name in ("volume", "curv", "edge") if phase2[name] < phase1[name]]
    if not gains:
        print(f"{change} and improved no geometry loss: keeping the phase 1 model.")
        return False
    print(f"{change}, but improved the geometry ({', '.join(gains)}): keeping its model.")
    return True


def _reason_to_stop(phase, epoch, evaluation, epochs_without_progress):
    """Why the phase should end after this epoch, or None to go on."""
    if epochs_without_progress >= phase.patience:
        return f"no better model for {phase.patience} epochs"
    if (phase.target_distper is not None and epoch >= phase.target_min_epoch
            and evaluation["disperglobal"] <= phase.target_distper):
        return f"DistPer {evaluation['disperglobal']:.2f}% reached the target of {phase.target_distper}%"
    return None


def _print_progress(phase, epoch_number, train, evaluation, lr, elapsed):
    print(f"  Phase {phase.number}, epoch {epoch_number}/{phase.max_epochs}: "
          f"train MSE={train['mse']:.6f}  eval MSE={evaluation['mse']:.6f}  "
          f"DistPer={evaluation['disperglobal']:.2f}%  "
          f"Vol={evaluation['volume']:.6f}  Curv={evaluation['curv']:.6f}  "
          f"Edge={evaluation['edge']:.6f}  MaxVtxL2={evaluation['max_vertex_l2']:.4f}  "
          f"GradN={train['grad_norm']:.4f}  LR={lr:.1e}  [{elapsed / 60:.1f} min]")
    if per_action_mse(evaluation):
        print(f"      per-action MSE: {describe_per_action_mse(evaluation)}")


# The model

def check_params(model, device):
    """Raise an error unless every trainable parameter is float32 and on ``device``."""
    wrong = [f"{name}: {param.dtype} on {param.device}"
             for name, param in model.named_parameters()
             if param.requires_grad and (param.dtype != torch.float32
                                         or param.device.type != torch.device(device).type)]
    if wrong:
        raise RuntimeError("Parameters with the wrong device or type: " + "; ".join(wrong))


def _compiled(model):
    """The model made faster by torch.compile, or the model itself where that doesn't work."""
    try:
        # The real compiling happens during the first epoch, where this try can't catch an
        # error. suppress_errors makes PyTorch go on without compiling in that case.
        import torch._dynamo
        torch._dynamo.config.suppress_errors = True
        return torch.compile(model, fullgraph=False)
    except Exception as exc:
        print(f"[WARN] torch.compile isn't available, training without it: {exc}")
        return model


def unwrapped(model):
    """The model itself, without the wrapper that ``torch.compile`` puts around it.

    Both share the same weights, but the wrapper prefixes every name in the state_dict
    with ``_orig_mod.``, and such a checkpoint wouldn't load into a normal model.
    """
    return getattr(model, "_orig_mod", model)
