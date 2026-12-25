"""The files a training run leaves behind: a line per epoch, loss plots, a line per run."""
from __future__ import annotations

import contextlib
import datetime
import json
import math
import os
import re
import subprocess
import time
from typing import Any

# Name of each metric in the code -> its name in the log files.
LOG_NAMES = {
    "mse": "mse",
    "volume": "volume",
    "curv": "curvature",
    "edge": "edge",
    "disperglobal": "distper_global",
    "disperperframemean": "distper_per_frame_mean",
    "total": "total",
}

# Name of each metric in the code -> title of its plot and ending of the file name.
PLOTS = {
    "mse": ("MSE", "MSE"),
    "volume": ("Volume", "Volume"),
    "curv": ("Curvature", "Curvature"),
    "edge": ("Edge", "Edge"),
    "disperglobal": ("DistPer Global", "DistPer_Global"),
    "disperperframemean": ("DistPer Per-Frame", "DistPer_PerFrame"),
    "total": ("Total", "Total"),
}


def _safe_token(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "run"


def for_log(metrics: dict[str, Any]) -> dict[str, float]:
    """The main metrics under the names used in the log files."""
    return {log_name: metrics[name] for name, log_name in LOG_NAMES.items()}


def per_action_mse(metrics: dict[str, Any]) -> dict[str, float]:
    """The entries that only a Categories model has, such as "mse_Walk"."""
    return {name: metrics[name] for name in sorted(metrics) if name.startswith("mse_")}


def describe_per_action_mse(metrics: dict[str, Any]) -> str:
    return ", ".join(f"{name.removeprefix('mse_')}={value:.6f}"
                     for name, value in per_action_mse(metrics).items())


class TrainingLogger:
    """Writes the epoch log and the loss plots of one training run."""

    def __init__(self, history_dir: str, plots_dir: str, action_name: str, character_name: str,
                 *, version: str = "default"):
        self.plots_dir = plots_dir
        self.action_name = action_name
        self.character_name = character_name
        self.version = version
        self.epochs: list[tuple[dict[str, float], dict[str, float]]] = []

        os.makedirs(history_dir, exist_ok=True)
        os.makedirs(plots_dir, exist_ok=True)
        started = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        self._run_name = f"{started}_{_safe_token(action_name)}"
        self.epoch_log_path = os.path.join(history_dir, f"{self._run_name}.jsonl")

    def log_epoch(self, *, phase: int, lr: float,
                  train_metrics: dict[str, Any], eval_metrics: dict[str, Any]) -> None:
        """Add one line to the epoch log. Epochs count on from phase 1 to phase 2."""
        train, evaluation = for_log(train_metrics), for_log(eval_metrics)
        self.epochs.append((train, evaluation))
        record = {
            "epoch": len(self.epochs),
            "phase": phase,
            "lr": lr,
            **{f"train_{name}": value for name, value in train.items()},
            **{f"eval_{name}": value for name, value in evaluation.items()},
            "version": self.version,
            "action": self.action_name,
            "character": self.character_name,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        with open(self.epoch_log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def write_plots(self, *, phase_boundary: int = 0) -> list[str]:
        """Write one plot per metric, with a line where phase 2 begins."""
        if not self.epochs:
            return []
        # On a computer without matplotlib, a finished run shouldn't fail for its plots.
        try:
            from matplotlib.figure import Figure
        except Exception as exc:
            print(f"[WARN] Could not import matplotlib for loss plots: {exc}")
            return []

        written = []
        epoch_numbers = range(1, len(self.epochs) + 1)
        for name, (title, suffix) in PLOTS.items():
            log_name = LOG_NAMES[name]
            fig = Figure()
            ax = fig.subplots()
            ax.plot(epoch_numbers, [train[log_name] for train, _ in self.epochs], label="Train")
            ax.plot(epoch_numbers, [evaluation[log_name] for _, evaluation in self.epochs], label="Eval")
            if phase_boundary > 0:
                ax.axvline(phase_boundary + 0.5, linestyle="--", color="gray", linewidth=1)
            ax.set_title(f"{self.action_name} - {title} (train vs eval)")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(title)
            ax.grid(True, alpha=0.3)
            ax.legend()
            fig.tight_layout()
            path = os.path.join(self.plots_dir, f"{self._run_name}_{suffix}.png")
            # 600 dpi, because the plots are printed in the thesis.
            fig.savefig(path, dpi=600, bbox_inches="tight")
            written.append(path)
        return written


# One line per finished run

def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def append_locked(filepath: str, line: str) -> None:
    """Add a line to a file that several trainings may write to at the same time."""
    lock_path = filepath + ".lock"
    while True:
        try:
            os.close(os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR))
            break
        except FileExistsError:
            with contextlib.suppress(OSError):
                # Left behind by a training that was stopped.
                if time.time() - os.path.getmtime(lock_path) > 30:
                    os.remove(lock_path)
            time.sleep(0.1)
    try:
        with open(filepath, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    finally:
        with contextlib.suppress(OSError):
            os.remove(lock_path)


def log_run(history_file: str, entry: dict[str, Any]) -> None:
    """Append the summary of a finished run to the history of all runs."""
    os.makedirs(os.path.dirname(history_file) or ".", exist_ok=True)
    append_locked(history_file, json.dumps({
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        **entry,
    }))


def per_vertex_l2(mse: float) -> float:
    """Typical distance of a vertex from its place.

    The MSE averages over x, y and z, so a vertex's squared distance is 3 times that.
    """
    return math.sqrt(3 * mse)
