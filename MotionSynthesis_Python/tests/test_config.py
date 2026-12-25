import os
import tempfile
import unittest

from config_loader import flatten_for_trainer, load_config
from data.actions import CATEGORY_VECTORS
from main import _category_vectors


class ConfigTest(unittest.TestCase):
    def test_settings_of_an_action_replace_the_general_ones(self):
        config = load_config("lstm_attn_pca")
        walk, jump = flatten_for_trainer(config, "Walk"), flatten_for_trainer(config, "Jump")
        self.assertEqual((walk["phase2_edge_weight"], walk["warmup_target_distper"]), (0.005, 0.6))
        self.assertEqual((jump["phase2_edge_weight"], jump["phase2_lr"]), (0.001, 5e-5))
        self.assertEqual(walk["phase2_lr"], 1e-4)
        self.assertEqual(walk["version"], "lstm_attn_pca")

    def test_the_action_does_not_change_the_config_itself(self):
        config = load_config()
        flatten_for_trainer(config, "Jump")
        self.assertEqual(flatten_for_trainer(config, None)["phase2_lr"], 1e-4)

    def load_own(self, text):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "own.yaml")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
            return load_config("lstm_attn_pca", path)

    def test_own_config_file_wins_and_keeps_the_rest(self):
        config = self.load_own("training: {seed: 7, phase2: {enabled: false}}\n"
                               "per_action: {Jump: {phase1: {max_epochs: 9}}}")
        walk, jump = flatten_for_trainer(config, "Walk"), flatten_for_trainer(config, "Jump")
        self.assertEqual((walk["seed"], walk["skip_phase2"]), (7, True))
        self.assertEqual((walk["warmup_epochs"], jump["warmup_epochs"]), (3000, 9))
        self.assertTrue(walk["config_path"].endswith("own.yaml"))

    def test_misspelled_settings_are_refused(self):
        with self.assertRaisesRegex(ValueError, "training.phase1.epochs, per_action.Walk.phase2.rate$"):
            self.load_own("training: {phase1: {epochs: 9}}\nper_action: {Walk: {phase2: {rate: 9}}}")

    def test_relative_path_starts_at_the_project(self):
        config = load_config(config_path="config/lstm_attn_pca.yaml")
        self.assertTrue(os.path.isabs(config["_meta"]["config_path"]))

    def test_unknown_version(self):
        with self.assertRaisesRegex(ValueError, "Available: lstm_attn_pca"):
            load_config("no_such_version")

    def test_category_vectors_match_the_deployed_ones(self):
        self.assertEqual(_category_vectors(load_config()["actions"]), CATEGORY_VECTORS)
