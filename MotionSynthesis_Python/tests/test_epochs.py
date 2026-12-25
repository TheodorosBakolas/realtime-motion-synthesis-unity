import contextlib
import io
import tempfile
import unittest

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.datasets import CustomDataset
from tests.small_character import StoredMesh, load_clip, with_category, write_character
from training.epochs import LossWeights, compute_losses, evaluate_epoch, train_epoch

CPU = torch.device("cpu")


class EpochTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            write_character(folder)
            cls.walk, cls.geometry = load_clip(folder, "Walk")
            cls.jump, cls.jump_geometry = load_clip(folder, "Jump")
        cls.loader = DataLoader(CustomDataset([cls.walk]))

    def evaluate(self, model, loader=None, geometry=None, **options):
        return evaluate_epoch(model, loader or self.loader, nn.MSELoss(), CPU,
                              geometry or self.geometry, **options)

    def test_a_perfect_model(self):
        result = self.evaluate(StoredMesh(self.walk.mesh_data))
        for name in ("mse", "disperglobal", "disperperframemean", "max_vertex_l2"):
            self.assertEqual(result[name], 0, name)
        for name in ("volume", "curv", "edge"):  # turning and rising keeps the shape
            self.assertAlmostEqual(result[name], 0, places=4, msg=name)
        self.assertTrue(torch.equal(result["predicted"], self.walk.mesh_data))

    def test_a_model_with_one_wrong_vertex(self):
        mesh = self.walk.mesh_data.clone()
        mesh[3, :3] += torch.tensor([0.0, 3.0, 4.0])
        result = self.evaluate(StoredMesh(mesh))
        self.assertAlmostEqual(result["max_vertex_l2"], 5, places=4)
        self.assertAlmostEqual(result["mse"], 25 / mesh.numel(), places=5)

    def test_total_uses_the_weights(self):
        model = StoredMesh(self.walk.mesh_data * 1.5)
        result = self.evaluate(model, weights=LossWeights(2.0, 3.0, 4.0, 5.0))
        self.assertAlmostEqual(
            result["total"],
            2 * result["mse"] + 3 * result["volume"] + 4 * result["curv"] + 5 * result["edge"], places=4)

    def test_share_of_the_geometry_weights(self):
        self.assertEqual(LossWeights(1.0, 0.2, 0.4, 0.6).with_geometry_share(0.5),
                         LossWeights(1.0, 0.1, 0.2, 0.3))

    def test_categories(self):
        """Every clip needs its own geometry, and its error is also listed on its own."""
        clips = [with_category(self.walk, [1.0, 0.0]), with_category(self.jump, [0.0, 1.0])]
        model = StoredMesh(self.jump.mesh_data)
        result = self.evaluate(model, DataLoader(CustomDataset(clips)),
                               {"Walk": self.geometry, "Jump": self.jump_geometry})
        self.assertEqual(result["mse_Jump"], 0)
        self.assertGreater(result["mse_Walk"], 0)
        self.assertAlmostEqual(result["mse"], result["mse_Walk"] / 2, places=6)
        self.assertEqual(model.category.tolist(), [[0.0, 1.0]])
        self.assertEqual(len(result["predicted"]), len(self.walk.mesh_data) + len(self.jump.mesh_data))

    def test_time_is_printed(self):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.evaluate(StoredMesh(self.walk.mesh_data), print_time=True)
        self.assertIn("per frame", printed.getvalue())

    def test_training_makes_the_model_better(self):
        model = StoredMesh(self.walk.mesh_data + 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=50)
        before = self.evaluate(model)["mse"]
        result = train_epoch(model, self.loader, nn.MSELoss(), optimizer, CPU, self.geometry,
                             bone_noise_sigma=0.01, grad_clip_norm=None)
        self.assertGreater(result["grad_norm"], 0)
        self.assertLess(self.evaluate(model)["mse"], before / 2)

    def test_large_gradients_are_limited(self):
        model = StoredMesh(self.walk.mesh_data + 100)
        before = model.mesh.detach().clone()
        result = train_epoch(model, self.loader, nn.MSELoss(), torch.optim.SGD(model.parameters(), lr=1),
                             CPU, self.geometry, grad_clip_norm=0.5)
        self.assertGreater(result["grad_norm"], 0.5)
        self.assertAlmostEqual((model.mesh - before).norm().item(), 0.5, places=3)

    def test_which_losses_steer_the_training(self):
        """Every vertex is where the clip wants it, but the cube is too large."""
        def gradient(weights, geometry_in_gradient=True):
            predicted = (self.walk.mesh_data * 1.5).requires_grad_()
            losses = compute_losses(predicted, self.walk.mesh_data * 1.5, self.geometry, nn.MSELoss(),
                                    weights, geometry_in_gradient)
            losses["total"].backward()
            return predicted.grad.abs().sum().item()

        self.assertEqual(gradient(LossWeights()), 0)
        for name in ("volume", "curvature", "edge"):
            with self.subTest(loss=name):
                self.assertGreater(gradient(LossWeights(**{name: 1.0})), 0)
                self.assertEqual(gradient(LossWeights(**{name: 1.0}), geometry_in_gradient=False), 0)
