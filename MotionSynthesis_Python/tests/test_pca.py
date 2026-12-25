import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from compute_pca_adequacy import adequacy
from pca import compute_pca_basis
from pca.compute_pca_basis import _load_clip, _resample_linear, compute_bases
from tests.small_character import CORNERS, FRAMES, write_character


class PcaTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        write_character(self.folder)

    def compute(self, action=None, n_components=64):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            compute_bases(action, n_components, data_path=self.folder, output_dir=self.folder)
        return printed.getvalue()

    def basis(self, name):
        with np.load(os.path.join(self.folder, f"pca_{name}.npz")) as file:
            return dict(file)

    def test_enough_components_give_the_clip_back(self):
        self.compute("Walk", n_components=20)
        basis = self.basis("Walk")
        mesh, rest = _load_clip("Walk", self.folder)
        np.testing.assert_array_equal(basis["rest_pose"], CORNERS.flatten())
        np.testing.assert_allclose(basis["V_pca"] @ basis["V_pca"].T, np.eye(20), atol=1e-5)

        result = adequacy(mesh.astype(np.float64) - rest, basis)
        self.assertAlmostEqual(result["var_capt"], 100, places=4)
        self.assertLess(result["max_vertex_l2"], 1e-4)

    def test_too_few_components_lose_something(self):
        self.compute("Walk", n_components=1)
        mesh, rest = _load_clip("Walk", self.folder)
        result = adequacy(mesh.astype(np.float64) - rest, self.basis("Walk"))
        self.assertLess(result["var_capt"], 99.9)
        self.assertGreater(result["max_vertex_l2"], 0.01)

    def test_one_file_per_model(self):
        printed = self.compute(n_components=5)
        for name in (*FRAMES, "Categories"):
            self.assertEqual(self.basis(name)["V_pca"].shape, (5, 24))
        # The basis of Categories comes from the frames of all four clips.
        self.assertIn(f"Categories: {sum(FRAMES.values())} frames", printed)

    def test_never_more_components_than_frames(self):
        self.compute("LookOverShoulder")
        frames = FRAMES["LookOverShoulder"]  # and the copies at 0.8 and 1.2 times the length
        self.assertEqual(len(self.basis("LookOverShoulder")["V_pca"]),
                         frames + round(frames * 0.8) + round(frames * 1.2))

    def test_command_line(self):
        arguments = ["compute_pca_basis", "Jump", "--n_components", "3",
                     "--data_path", self.folder, "--output_dir", self.folder]
        with mock.patch.object(sys, "argv", arguments), contextlib.redirect_stdout(io.StringIO()):
            compute_pca_basis.main()
        self.assertEqual(len(self.basis("Jump")["V_pca"]), 3)

    def test_missing_clips(self):
        self.assertIn("[SKIP]", self.compute("Run"))
        self.folder = os.path.join(self.folder, "empty")
        self.assertIn("No mesh data", self.compute("Categories"))

    def test_rest_pose_is_the_first_frame_if_there_is_no_file(self):
        os.remove(os.path.join(self.folder, "Paladin_Walk", "Paladin_Walk_rest_vertices.npy"))
        mesh, rest = _load_clip("Walk", self.folder)
        np.testing.assert_array_equal(rest, mesh[0])

    def test_other_speed(self):
        clip = np.array([[0.0], [2.0], [4.0]])
        self.assertEqual(_resample_linear(clip, 5).flatten().tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(_resample_linear(clip, 3).flatten().tolist(), [0, 2, 4])
