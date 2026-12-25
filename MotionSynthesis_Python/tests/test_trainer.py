import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

import torch
from torch.utils.data import DataLoader

from config_loader import flatten_for_trainer, load_config
from data.datasets import CustomDataset
from tests.small_character import StoredMesh, load_clip, write_clip
from training.epochs import LossWeights
from training.logger import TrainingLogger
from training.trainer import Phase, Trainer, _compiled, is_worth_it, unwrapped


class TrainerTest(unittest.TestCase):
    """The model starts 1 away from the right mesh, and Adam moves it by about ``lr`` per epoch."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        for replacement in (mock.patch.object(TrainingLogger, "write_plots", return_value=[]),
                            contextlib.redirect_stdout(io.StringIO())):
            self.printed = replacement.__enter__()
            self.addCleanup(replacement.__exit__, None, None, None)
        write_clip(self.folder, "Walk", 10)
        self.clip, self.geometry = load_clip(self.folder)
        self.model_path = os.path.join(self.folder, "models", "best.pth")

    def train(self, **settings):
        """Train with a few epochs. Returns the trainer and the predicted mesh."""
        cfg = flatten_for_trainer(load_config(), "Walk")
        cfg.update(
            warmup_epochs=5, num_epochs=5, phase1_lr=0.1, phase2_lr=0.05, warmup_target_distper=0.0,
            geom_ramp_epochs=0, bone_noise_sigma=0.0, use_torch_compile=False, use_amp=False,
            training_history_dir=tempfile.mkdtemp(dir=self.folder), loss_plots_dir=self.folder,
            training_history_file=os.path.join(self.folder, "history.jsonl"),
        )
        self.assertLessEqual(set(settings), set(cfg))
        cfg.update(settings)
        loader = DataLoader(CustomDataset([self.clip]))
        trainer = Trainer(StoredMesh(self.clip.mesh_data + 1), loader, loader, self.geometry, cfg,
                          torch.device("cpu"), self.model_path,
                          action_name="Walk", character_name="Paladin")
        _, mesh = trainer.run()
        return trainer, mesh

    def epoch_log(self, trainer):
        with open(trainer.logger.epoch_log_path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle]

    def phases(self, trainer):
        return [line["phase"] for line in self.epoch_log(trainer)]

    def error(self, mesh):
        return (mesh - self.clip.mesh_data).abs().mean().item()

    def test_both_phases_improve_the_model(self):
        trainer, mesh = self.train()
        self.assertEqual(self.phases(trainer), [1] * 5 + [2] * 5)
        errors = [line["eval_mse"] for line in self.epoch_log(trainer)]
        self.assertEqual(errors, sorted(errors, reverse=True))
        self.assertAlmostEqual(self.error(mesh), 1 - 5 * 0.1 - 5 * 0.05, delta=0.03)

    def test_the_saved_model_is_the_reported_one(self):
        _, mesh = self.train()
        self.assertTrue(torch.equal(torch.load(self.model_path, weights_only=True)["mesh"], mesh))
        self.assertEqual(os.listdir(os.path.dirname(self.model_path)), ["best.pth"])
        with open(os.path.join(self.folder, "history.jsonl"), encoding="utf-8") as handle:
            summary = json.loads(handle.read())
        self.assertAlmostEqual(summary["best_eval"]["mse"], self.error(mesh) ** 2, places=3)
        self.assertEqual((summary["best_epoch"], summary["num_epochs"]), (10, 10))
        self.assertLess(summary["best_eval"]["mse"], summary["phase1_eval"]["mse"])

    def test_the_best_epoch_wins_not_the_last(self):
        # Steps of 0.6 go past the right mesh and come back.
        trainer, mesh = self.train(phase1_lr=0.6, skip_phase2=True)
        errors = [line["eval_mse"] for line in self.epoch_log(trainer)]
        self.assertLess(min(errors), errors[-1])
        self.assertAlmostEqual(self.error(mesh) ** 2, min(errors), places=3)

    def test_phase_2_switched_off(self):
        trainer, _ = self.train(skip_phase2=True)
        self.assertEqual(self.phases(trainer), [1] * 5)

    def test_phase_1_ends_when_the_target_is_reached(self):
        trainer, _ = self.train(warmup_epochs=50, warmup_target_distper=1000.0,
                                warmup_target_min_epoch=3, skip_phase2=True)
        self.assertEqual(len(self.phases(trainer)), 4)
        self.assertIn("reached the target", self.printed.getvalue())

    def test_a_phase_ends_without_progress(self):
        without_progress = dict(phase1_lr=0.0, warmup_patience=3, warmup_min_lr=0.0, skip_phase2=True)
        trainer, _ = self.train(**without_progress)
        self.assertEqual(len(self.phases(trainer)), 4)  # the first epoch is the best one
        trainer, _ = self.train(**without_progress, use_early_stopping=False)
        self.assertEqual(len(self.phases(trainer)), 5)

    def test_phase_1_model_stays_if_phase_2_makes_it_worse(self):
        trainer, mesh = self.train(phase2_lr=40.0)
        self.assertEqual(self.phases(trainer), [1] * 5 + [2] * 5)
        self.assertAlmostEqual(self.error(mesh), 0.5, delta=0.03)
        self.assertTrue(torch.equal(torch.load(self.model_path, weights_only=True)["mesh"], mesh))
        self.assertIn("keeping the phase 1 model", self.printed.getvalue())

    def test_no_epochs_leave_the_model_as_it_is(self):
        trainer, mesh = self.train(warmup_epochs=0, num_epochs=0)
        self.assertEqual(trainer.logger.epochs, [])
        self.assertAlmostEqual(self.error(mesh), 1, places=5)

    def test_learning_rate_falls_without_progress(self):
        # Steps this small don't count as progress.
        settings = dict(warmup_epochs=0, num_epochs=6, phase2_lr=1e-5, scheduler_patience=0, min_lr=0.0)

        def rates(**more):
            trainer, _ = self.train(**settings, **more)
            return [line["lr"] / 1e-5 for line in self.epoch_log(trainer)]

        self.assertEqual(rates(fs_eval_interval=1), [1, 1, 0.5, 0.25, 0.125, 0.0625])
        self.assertEqual(rates(fs_eval_interval=2), [1, 1, 1, 0.5, 0.5, 0.25])
        self.assertEqual(rates(use_scheduler=False), [1] * 6)

    def test_saving_waits_for_a_file_in_use(self):
        replace = os.replace
        with mock.patch("os.replace", side_effect=[PermissionError, *[mock.DEFAULT] * 20], wraps=replace):
            self.train(skip_phase2=True)
        self.assertTrue(os.path.exists(self.model_path))

    def test_saving_a_file_that_stays_in_use(self):
        with mock.patch("os.replace", side_effect=PermissionError), mock.patch("time.sleep"):
            self.train(skip_phase2=True)
        self.assertIn("is in use", self.printed.getvalue())
        self.assertTrue(os.path.exists(self.model_path + ".tmp"))

    def test_wrong_number_type_is_refused(self):
        self.clip.mesh_data = self.clip.mesh_data.double()
        with self.assertRaisesRegex(RuntimeError, "mesh: torch.float64"):
            self.train()


class PhaseTest(unittest.TestCase):
    def test_geometry_weights_grow(self):
        weights = LossWeights(1.0, 0.2, 0.4, 0.8)
        phase = Phase(2, None, weights, 10, 0.1, 0, 5, 5, 0.5, 0, ramp_epochs=4)
        self.assertEqual(phase.weights_in(0), LossWeights(1.0))
        self.assertEqual(phase.weights_in(1), LossWeights(1.0, 0.05, 0.1, 0.2))
        self.assertEqual(phase.weights_in(4), weights)
        self.assertEqual(phase.weights_in(9), weights)


class WorthItTest(unittest.TestCase):
    """Phase 1 ended with a DistPer of 1%, and 1.5 percentage points more are allowed."""

    def is_worth_it(self, distper, volume):
        phase1 = {"disperglobal": 1.0, "volume": 0.1, "curv": 0.1, "edge": 0.1}
        with contextlib.redirect_stdout(io.StringIO()):
            return is_worth_it(phase1, {**phase1, "disperglobal": distper, "volume": volume}, 1.5)

    def test_better_positions(self):
        self.assertTrue(self.is_worth_it(distper=0.9, volume=0.2))

    def test_slightly_worse_positions_need_a_better_shape(self):
        self.assertTrue(self.is_worth_it(distper=2.0, volume=0.05))
        self.assertFalse(self.is_worth_it(distper=2.0, volume=0.1))

    def test_much_worse_positions(self):
        self.assertFalse(self.is_worth_it(distper=3.0, volume=0.0))


class CompiledModelTest(unittest.TestCase):
    def test_checkpoints_keep_the_normal_names(self):
        model = StoredMesh(torch.zeros(2, 3))
        self.assertEqual(list(unwrapped(_compiled(model)).state_dict()), ["mesh"])

    def test_training_goes_on_where_compiling_fails(self):
        model = StoredMesh(torch.zeros(2, 3))
        with mock.patch("torch.compile", side_effect=RuntimeError("no compiler")), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertIs(_compiled(model), model)
