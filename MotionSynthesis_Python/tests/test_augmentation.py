import math
import unittest

import torch

from data.datasets import MAX_BONES, Animation
from tests.small_character import turned
from training.augmentation import (
    _quaternion_to_rotation_matrix,
    _rotation_matrix_to_quaternion,
    augment_speed_variants,
    inject_bone_noise,
)


def turning_clip(num_frames, angle):
    """One bone that turns by ``angle`` around z and rises by 1, with a mesh of one vertex."""
    bones = torch.zeros(num_frames, MAX_BONES, 4, 4)
    for frame, share in enumerate(torch.linspace(0, 1, num_frames)):
        bones[frame, 0] = torch.from_numpy(turned(share.item() * angle))
        bones[frame, 0, 2, 3] = share
    mesh = torch.linspace(0, 1, num_frames).view(-1, 1).repeat(1, 3)
    return Animation(bones.view(num_frames, -1), mesh, mesh.mean(dim=0, keepdim=True), "Paladin", "Turn",
                     category_vector=[1.0, 0.0])


def bone(clip, frame, number=0):
    return clip.bones_matrices.view(-1, MAX_BONES, 4, 4)[frame, number]


class SpeedVariantTest(unittest.TestCase):
    def test_one_copy_per_speed_after_the_originals(self):
        clip = turning_clip(10, 1.0)
        variants = augment_speed_variants([clip], (0.5, 1.0, 1.2))  # 1.0 would be the same clip again
        self.assertEqual([len(variant.mesh_data) for variant in variants], [10, 5, 12])
        self.assertIs(variants[0], clip)
        self.assertEqual({variant.action_name for variant in variants}, {"Turn"})
        self.assertEqual(variants[1].category_vector, [1.0, 0.0])
        self.assertEqual(len(clip.bones_matrices), 10)

    def test_the_movement_stays_the_same(self):
        for angle in (1.0, 3.0):
            with self.subTest(angle=angle):
                slow = augment_speed_variants([turning_clip(5, angle)], (1.8,))[1]  # 9 frames
                self.assertEqual(len(slow.mesh_data), 9)
                for frame in range(9):
                    expected = torch.from_numpy(turned(frame / 8 * angle))
                    expected[2, 3] = frame / 8
                    torch.testing.assert_close(bone(slow, frame), expected, atol=1e-5, rtol=0)
                    self.assertAlmostEqual(slow.mesh_data[frame, 0].item(), frame / 8, places=5)

    def test_a_clip_never_gets_shorter_than_two_frames(self):
        self.assertEqual(len(augment_speed_variants([turning_clip(4, 1.0)], (0.1,))[1].mesh_data), 2)


class QuaternionTest(unittest.TestCase):
    def test_there_and_back(self):
        """Half turns use the special cases, where the usual formula would divide by zero."""
        half_turns = [torch.diag(torch.tensor(signs)) for signs in
                      ([1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0])]
        rotations = torch.stack([torch.eye(3), *half_turns,
                                 torch.from_numpy(turned(math.radians(200)))[:3, :3]])
        quaternions = _rotation_matrix_to_quaternion(rotations)
        torch.testing.assert_close(quaternions.norm(dim=-1), torch.ones(5))
        torch.testing.assert_close(_quaternion_to_rotation_matrix(quaternions), rotations, atol=1e-5, rtol=0)


class BoneNoiseTest(unittest.TestCase):
    def setUp(self):
        self.bones = turning_clip(6, 1.0).bones_matrices.unsqueeze(0)

    def test_noisy_bones_are_still_rotations(self):
        torch.manual_seed(0)
        noisy = inject_bone_noise(self.bones, sigma=0.05)
        rotations = noisy.view(6, MAX_BONES, 4, 4)[:, 0, :3, :3]
        self.assertGreater((noisy - self.bones).abs().max().item(), 0.01)
        torch.testing.assert_close(rotations @ rotations.mT, torch.eye(3).expand(6, 3, 3), atol=1e-5, rtol=0)
        torch.testing.assert_close(torch.linalg.det(rotations), torch.ones(6))

    def test_positions_and_unused_bones_stay_the_same(self):
        noisy = inject_bone_noise(self.bones, sigma=0.05).view(6, MAX_BONES, 4, 4)
        original = self.bones.view(6, MAX_BONES, 4, 4)
        self.assertTrue(torch.equal(noisy[:, 1:], original[:, 1:]))
        self.assertTrue(torch.equal(noisy[:, 0, :, 3], original[:, 0, :, 3]))

    def test_no_noise(self):
        self.assertIs(inject_bone_noise(self.bones, sigma=0), self.bones)
