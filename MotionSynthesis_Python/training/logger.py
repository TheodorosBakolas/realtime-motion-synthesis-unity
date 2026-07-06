"""Per-run training logs and plots."""
from __future__ import annotations

import datetime
import json
import os
import re
from typing import Any


def _safe_token(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "run"


class TrainingLogger:
    """Write timestamped epoch logs and loss plots for one training run."""

    PLOT_SPECS = {
        "mse": ("MSE", "MSE"),
        "volume": ("Volume", "Volume"),
        "curvature": ("Curvature", "Curvature"),
        "edge": ("Edge", "Edge"),
        "dpg": ("DistPer Global", "DistPer_Global"),
        "dpf": ("DistPer Per-Frame", "DistPer_PerFrame"),
        "total": ("Total", "Total"),
    }

    def __init__(
        self,
        history_dir: str,
        plots_dir: str,
        action_name: str,
        character_name: str,
        *,
        version: str = "default",
    ):
        self.history_dir = history_dir
        self.plots_dir = plots_dir
        self.action_name = action_name
        self.character_name = character_name
        self.version = version
        self.timestamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        self.safe_action = _safe_token(action_name)

        os.makedirs(self.history_dir, exist_ok=True)
        os.makedirs(self.plots_dir, exist_ok=True)
        self.epoch_log_path = os.path.join(
            self.history_dir,
            f"{self.timestamp}_{self.safe_action}.jsonl",
        )

    def log_epoch(
        self,
        *,
        epoch: int,
        phase: int,
        lr: float,
        train_metrics: dict[str, Any],
        eval_metrics: dict[str, Any],
        extra: dict[str, Any] | None = None,
    ) -> None:
        record = {
            "epoch": epoch,
            "phase": phase,
            "lr": lr,
            "train_mse": train_metrics.get("mse", 0.0),
            "train_volume": train_metrics.get("volume", 0.0),
            "train_curvature": train_metrics.get("curv", 0.0),
            "train_edge": train_metrics.get("edge", 0.0),
            "train_distper_global": train_metrics.get("disperglobal", 0.0),
            "train_distper_per_frame_mean": train_metrics.get("disperperframemean", 0.0),
            "train_total_loss": train_metrics.get("total", 0.0),
            "eval_mse": eval_metrics.get("mse", 0.0),
            "eval_volume": eval_metrics.get("volume", 0.0),
            "eval_curvature": eval_metrics.get("curv", 0.0),
            "eval_edge": eval_metrics.get("edge", 0.0),
            "eval_distper_global": eval_metrics.get("disperglobal", 0.0),
            "eval_distper_per_frame_mean": eval_metrics.get("disperperframemean", 0.0),
            "eval_total_loss": eval_metrics.get("total", 0.0),
            "version": self.version,
            "action": self.action_name,
            "character": self.character_name,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        if extra:
            record.update(extra)
        with open(self.epoch_log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def write_plots(self, loss_lists: dict[str, tuple[list[float], list[float]]],
                    *, phase_boundary: int | None = None) -> list[str]:
        """Write one train-vs-eval plot for each tracked metric."""
        # matplotlib is optional here - on a headless training box we skip the
        # plots instead of aborting a finished run, so the import failure is swallowed.
        try:
            import matplotlib.pyplot as plt
        except Exception as exc:
            print(f"[WARN] Could not import matplotlib for loss plots: {exc}")
            return []

        written = []
        for key, (title, suffix) in self.PLOT_SPECS.items():
            train_values, eval_values = loss_lists.get(key, ([], []))
            if not train_values and not eval_values:
                continue
            fig, ax = plt.subplots()
            if train_values:
                ax.plot(range(1, len(train_values) + 1), train_values, label="Train")
            if eval_values:
                ax.plot(range(1, len(eval_values) + 1), eval_values, label="Eval")
            if phase_boundary and phase_boundary > 0:
                ax.axvline(phase_boundary + 0.5, linestyle="--", color="gray", linewidth=1)
            ax.set_title(f"{self.action_name} - {title} (train vs eval)")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(title)
            ax.grid(True, alpha=0.3)
            ax.legend()
            fig.tight_layout()
            path = os.path.join(
                self.plots_dir,
                f"{self.timestamp}_{self.safe_action}_{suffix}.png",
            )
            # dpi=600 is deliberately high because these are print-quality thesis
            # figures; each PNG is a few MB, so all seven metrics per run are slow to write.
            fig.savefig(path, dpi=600, bbox_inches="tight")
            plt.close(fig)
            written.append(path)
        return written