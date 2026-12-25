import unittest

import torch

from training.metrics import DistancePercentageGlobal, DistancePercentagePerFrameMean

AVERAGE = torch.zeros(4, 3)


class DistPerTest(unittest.TestCase):
    def setUp(self):
        # A calm first frame and a second one that moves ten times as much.
        self.original = torch.stack([torch.ones(12), torch.full((12,), 10.0)])

    def test_perfect_prediction(self):
        for metric in (DistancePercentageGlobal, DistancePercentagePerFrameMean):
            self.assertEqual(metric(self.original, self.original, AVERAGE).item(), 0)

    def test_predicting_only_the_average_mesh_is_100_percent(self):
        for metric in (DistancePercentageGlobal, DistancePercentagePerFrameMean):
            self.assertAlmostEqual(metric(self.original, torch.zeros(2, 12), AVERAGE).item(), 100, places=4)

    def test_error_in_a_calm_frame(self):
        predicted = self.original.clone()
        predicted[0] = 0
        # Half of the frames are completely wrong, but they hold little of the movement.
        self.assertAlmostEqual(
            DistancePercentagePerFrameMean(self.original, predicted, AVERAGE).item(), 50, places=4)
        self.assertAlmostEqual(
            DistancePercentageGlobal(self.original, predicted, AVERAGE).item(), 100 / 101 ** 0.5, places=4)

    def test_clip_without_movement_gives_a_finite_result(self):
        still = torch.zeros(2, 12)
        self.assertEqual(DistancePercentageGlobal(still, still, AVERAGE).item(), 0)

    def test_both_shapes_of_a_clip(self):
        predicted = self.original + 1
        self.assertEqual(
            DistancePercentageGlobal(self.original, predicted, AVERAGE),
            DistancePercentageGlobal(self.original.view(2, 4, 3), predicted.view(2, 4, 3), AVERAGE.view(1, 12)))
