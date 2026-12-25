import math
import unittest

import torch

from tests.small_character import CORNERS, FACES
from training.losses import (
    build_edges_from_faces,
    build_laplacian_matrix,
    compute_edge_length_loss_sequence,
    compute_rest_edge_lengths,
    compute_volume_loss_sequence,
    curvature_loss_sequence,
    mesh_volume_from_faces_torch,
)

CUBE = torch.from_numpy(CORNERS)
TRIANGLES = torch.from_numpy(FACES).long()


def clip(*scales, moved_by=0.0):
    """A clip with one frame per scale, each one a cube of that size: (T, 24)."""
    return torch.stack([(CUBE * scale + moved_by).flatten() for scale in scales])


class GeometryLossTest(unittest.TestCase):
    """The size of a cube tells what each loss has to be."""

    def volume(self, meshes):
        return compute_volume_loss_sequence(meshes, TRIANGLES, torch.tensor(8.0), 8).item()

    def edges(self, meshes):
        edges = build_edges_from_faces(TRIANGLES)
        return compute_edge_length_loss_sequence(
            meshes, edges, compute_rest_edge_lengths(CUBE, edges), 8).item()

    def curvature(self, meshes):
        return curvature_loss_sequence(meshes, CUBE, build_laplacian_matrix(8, FACES), 8).item()

    def test_no_loss_while_the_shape_stays_the_same(self):
        for loss in (self.volume, self.edges, self.curvature):
            with self.subTest(loss=loss.__name__):
                self.assertAlmostEqual(loss(clip(1, 1, moved_by=5.0)), 0, places=4)

    def test_twice_the_size(self):
        self.assertAlmostEqual(self.volume(clip(2)), math.log(8), places=5)
        self.assertAlmostEqual(self.edges(clip(2)), math.log(2), places=5)
        self.assertAlmostEqual(self.curvature(clip(2)), math.log(2), places=4)

    def test_growing_and_shrinking_count_the_same(self):
        for loss in (self.volume, self.edges, self.curvature):
            with self.subTest(loss=loss.__name__):
                self.assertAlmostEqual(loss(clip(2)), loss(clip(0.5)), places=4)

    def test_average_over_the_frames(self):
        self.assertAlmostEqual(self.volume(clip(1, 2)), math.log(8) / 2, places=5)

    def test_flat_mesh_gives_a_finite_loss(self):
        for loss in (self.volume, self.edges, self.curvature):
            with self.subTest(loss=loss.__name__):
                self.assertTrue(math.isfinite(loss(clip(0))))


class MeshTest(unittest.TestCase):
    def test_volume(self):
        self.assertAlmostEqual(mesh_volume_from_faces_torch(CUBE, TRIANGLES).item(), 8, places=5)
        self.assertAlmostEqual(mesh_volume_from_faces_torch(CUBE + 9, TRIANGLES).item(), 8, places=2)

    def test_every_edge_is_listed_once(self):
        edges = build_edges_from_faces(TRIANGLES)
        self.assertEqual(len(edges), 18)
        self.assertTrue((edges[:, 0] < edges[:, 1]).all())

    def test_laplacian_compares_a_vertex_with_its_neighbors(self):
        laplacian = build_laplacian_matrix(9, FACES)  # vertex 8 belongs to no triangle
        torch.testing.assert_close(laplacian.sum(dim=1)[:8], torch.zeros(8), atol=1e-6, rtol=0)
        self.assertEqual(laplacian[8].tolist(), [0.0] * 8 + [1.0])
        neighbors = {tuple(edge) for edge in build_edges_from_faces(TRIANGLES).tolist()}
        for i in range(8):
            for j in range(i):
                self.assertEqual(laplacian[i, j].item() < 0, (j, i) in neighbors)
