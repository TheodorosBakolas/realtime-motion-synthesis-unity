import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

import main
from data.actions import ACTIONS
from tests.small_character import FRAMES, write_character
from training.logger import TrainingLogger

SETTINGS = """
architecture:
  encoder: {hidden_size: 8, num_layers: 1}
  first_pose_encoder: {proj_dim: 7}
  decoder: {fc_hidden: 6}
training:
  phase1: {max_epochs: 2}
  phase2: {max_epochs: 2}
  gpu: {torch_compile: false}
per_action:
  Turn: {phase2: {max_epochs: 2}}
  LookOverShoulder: {phase2: {max_epochs: 2}}
  Categories: {phase1: {max_epochs: 2}, phase2: {max_epochs: 2}}
"""


class CommandTest(unittest.TestCase):
    """Every command from start to finish, in a folder that only has the small character."""

    @classmethod
    def setUpClass(cls):
        project = os.getcwd()
        cls.folder = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.folder)
        cls.addClassCleanup(os.chdir, project)
        os.chdir(cls.folder)
        write_character(main.BASE_NPY_PATH)
        cls.small = cls.write_config("small.yaml", SETTINGS)
        cls.run_command("compute-pca", "--n_components", "5")
        # Drawing the plots takes longer than everything else here. One test below keeps them.
        with mock.patch.object(TrainingLogger, "write_plots", return_value=[]):
            cls.trained = cls.run_command("train-evaluate", "--config", cls.small)

    @staticmethod
    def write_config(name, text):
        with open(name, "w", encoding="utf-8") as handle:
            handle.write(text)
        return os.path.abspath(name)

    @staticmethod
    def run_command(*arguments):
        printed = io.StringIO()
        with mock.patch.object(sys, "argv", ["main.py", *arguments]), contextlib.redirect_stdout(printed):
            main.main()
        return printed.getvalue()

    def test_train_makes_one_model_per_action_and_one_for_all(self):
        self.assertEqual(sorted(os.listdir(main.TRAINED_MODELS_DIR)),
                         sorted(f"best_model_{name}.pth" for name in (*ACTIONS, "Categories")))
        model = main.load_checkpoint(os.path.join(main.TRAINED_MODELS_DIR, "best_model_Categories.pth"))
        self.assertEqual(model.category_size, 4)

    def test_train_saves_the_movements(self):
        for action, frames in FRAMES.items():
            mesh = np.load(os.path.join(main.BASE_NPY_PATH, f"Paladin_{action}_evaluation.npy"))
            self.assertEqual(mesh.shape, (frames, 24))
        mesh = np.load(os.path.join(main.BASE_NPY_PATH, "Paladin_Categories_evaluation.npy"))
        self.assertEqual(mesh.shape, (sum(FRAMES.values()), 24))

    def test_train_keeps_a_log(self):
        with open("train_Walk.log", encoding="utf-8") as handle:
            log = handle.read()
        self.assertIn("Training: Walk", log)
        self.assertNotIn("Training: Jump", log)

    def test_evaluate_shows_every_model(self):
        for name in (*ACTIONS, "Categories (average of 4 clips)"):
            self.assertRegex(self.trained, rf"\n{name.replace('(', '.').replace(')', '.')}: DistPer=\d")

    def test_train_again_goes_on_from_the_last_model(self):
        self.assertIn("using fresh weights", self.trained)
        self.assertIn("Continuing from", self.run_command("train", "Walk", "--config", self.small))
        self.assertGreater(len(os.listdir("losses")), 5)

    def test_synthesis(self):
        with mock.patch.object(main, "SUBMITTED_CHECKPOINTS_DIR", main.TRAINED_MODELS_DIR):
            self.run_command("synthesis")
        made = [name for name in os.listdir(main.BASE_NPY_PATH) if name.startswith("synthesis")]
        self.assertEqual(len(made), 19)
        mesh = np.load(os.path.join(main.BASE_NPY_PATH, "synthesis_Walk_Jump_30_70.npy"))
        self.assertEqual(mesh.shape, (FRAMES["Jump"], 24))  # as long as the longer clip
        self.assertTrue(os.path.exists(os.path.join(main.BASE_NPY_PATH, "Categories.npy")))

    def test_models_that_are_not_there(self):
        self.assertIn("[SKIP]", self.run_command("evaluate", "Walk"))
        self.assertIn("cannot run synthesis", self.run_command("synthesis"))

    def test_actions_that_are_not_there(self):
        self.assertIn("No animation data found for 'Run'", self.run_command("train", "Run"))

    def test_folder_without_clips(self):
        config = self.write_config("empty.yaml", "character: {data_path: .}")
        self.assertIn("ERROR: No animation data", self.run_command("train", "--config", config))

    def test_no_command_shows_the_help(self):
        self.assertIn("train-evaluate", self.run_command())


class HelperTest(unittest.TestCase):
    def test_models_meant_by_the_command_line(self):
        self.assertEqual(main._names_to_run(None, ["Walk", "Jump"]), ["Walk", "Jump", "Categories"])
        self.assertEqual(main._names_to_run("all", ["Walk", "Jump"]), ["Walk", "Jump", "Categories"])
        self.assertEqual(main._names_to_run("per-action", ["Walk", "Jump"]), ["Walk", "Jump"])
        self.assertEqual(main._names_to_run("Walk", ["Walk", "Jump"]), ["Walk"])

    def test_missing_basis_says_what_to_do(self):
        with self.assertRaisesRegex(FileNotFoundError, "compute-pca"):
            main._load_pca_basis("Walk", "no_such_folder")

    def test_an_error_is_in_the_log_too(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "run.log")
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                with main._log_to(path):
                    raise ValueError("something went wrong")
            with open(path, encoding="utf-8") as handle:
                self.assertIn("something went wrong", handle.read())

    def test_same_seed_same_numbers(self):
        main._set_seed(3)
        first = torch.rand(2).tolist() + np.random.rand(2).tolist()
        main._set_seed(3)
        self.assertEqual(torch.rand(2).tolist() + np.random.rand(2).tolist(), first)
