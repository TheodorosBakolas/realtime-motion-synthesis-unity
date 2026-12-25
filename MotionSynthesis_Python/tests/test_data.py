import os
import tempfile
import unittest

import numpy as np
import torch

from data.datasets import MAX_BONES, CustomDataset, load_bones
from data.loading import load_animations_from_folders
from tests.small_character import CORNERS, FRAMES, NUM_BONES, load_clip, write_character, write_clip


class BoneFileTest(unittest.TestCase):
    def load(self, array):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bones.npy")
            np.save(path, array)
            return load_bones(path)

    def test_missing_bones_are_filled_with_zeros(self):
        bones = self.load(np.ones((5, 2, 4, 4)))
        self.assertEqual(bones.shape, (5, MAX_BONES * 16))
        self.assertTrue((bones[:, :32] == 1).all() and (bones[:, 32:] == 0).all())
        self.assertEqual(bones.dtype, torch.float32)

    def test_extra_bones_are_dropped(self):
        self.assertEqual(self.load(np.ones((2, MAX_BONES + 7, 16))).shape, (2, MAX_BONES * 16))

    def test_wrong_shapes_are_refused(self):
        for shape in ((5, 2, 3, 4), (5, 2, 12), (5, 32)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.load(np.ones(shape))


class LoadClipsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def test_every_folder_is_one_clip(self):
        write_character(self.folder)
        clips = load_animations_from_folders(self.folder, torch.device("cpu"))
        self.assertEqual({action: len(found[0].mesh_data) for action, found in clips.items()}, FRAMES)
        self.assertEqual(clips["Jump"][0].character_name, "Paladin")

    def test_average_mesh(self):
        write_clip(self.folder, "Walk", 10)
        clip, _ = load_clip(self.folder)
        # The cube turns around its middle and rises from 0 to 1.
        torch.testing.assert_close(clip.Avg_mesh.mean(dim=0), torch.tensor([0.0, 0.0, 0.5]))

    def test_incomplete_folder_and_other_files_are_skipped(self):
        write_clip(self.folder, "Walk", 10)
        write_clip(self.folder, "Jump", 10)
        os.remove(os.path.join(self.folder, "Paladin_Jump", "Paladin_Jump_bone_transforms.npy"))
        open(os.path.join(self.folder, "notes.txt"), "w").close()
        self.assertEqual(list(load_animations_from_folders(self.folder, torch.device("cpu"))), ["Walk"])

    def test_geometry(self):
        write_clip(self.folder, "Walk", 10)
        _, geometry = load_clip(self.folder)
        self.assertEqual(geometry.num_vertices, 8)
        self.assertAlmostEqual(geometry.volume.item(), 8.0, places=5)
        # 12 sides of the cube, 2 long, and 6 diagonals between the triangles.
        self.assertEqual(sorted(round(length, 3) for length in geometry.edge_lengths.tolist()),
                         [2.0] * 12 + [2.828] * 6)

    def test_dataset_starts_from_the_first_frame(self):
        write_clip(self.folder, "Walk", 10)
        clip, _ = load_clip(self.folder)
        bones, first_pose, mesh, _ = CustomDataset([clip])[0]
        self.assertEqual(bones.shape, (10, MAX_BONES * 16))
        self.assertEqual(int((bones[0] != 0).any()), 1)
        self.assertTrue((bones[:, NUM_BONES * 16:] == 0).all())
        torch.testing.assert_close(first_pose, torch.from_numpy(CORNERS).flatten())
        self.assertEqual(mesh.shape, (10, 24))
