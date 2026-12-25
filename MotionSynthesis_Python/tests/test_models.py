import contextlib
import io
import os
import tempfile
import unittest

import numpy as np
import torch

from data.datasets import MAX_BONES
from main import _continue_from_checkpoint, decode_blend, loop_to_length, slerp
from models import load_checkpoint
from tests.small_character import CORNERS, small_model


def inputs(num_frames, batch=1):
    return torch.randn(batch, num_frames, MAX_BONES * 16), torch.randn(batch, CORNERS.size)


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "model.pth")

    def test_one_mesh_per_frame(self):
        self.assertEqual(small_model()(*inputs(6, batch=2)).shape, (2, 6, 24))

    def test_output_stays_in_the_space_of_the_pca(self):
        """The basis only holds the first 5 numbers, so the others never change."""
        meshes = small_model()(*inputs(6))[0]
        torch.testing.assert_close(meshes[:, 5:], torch.tensor(CORNERS.flatten()[5:] + 0.1).expand(6, -1))
        self.assertGreater((meshes[0, :5] - meshes[1, :5]).abs().max().item(), 0)

    def test_the_category_changes_the_movement(self):
        model, clip = small_model(category_size=4), inputs(6)

        def difference():
            with torch.no_grad():
                walk, jump = (model(*clip, torch.eye(4)[[number]]) for number in (3, 2))
            return (walk - jump).abs().max().item()

        self.assertEqual(difference(), 0)  # nothing learned yet
        torch.nn.init.normal_(model.decoder.film.film[-1].weight)
        self.assertGreater(difference(), 0)

    def test_saved_model_comes_back_the_same(self):
        clip = inputs(6)
        for category_size, prefix in ((None, ""), (4, ""), (None, "_orig_mod.")):
            with self.subTest(category_size=category_size, prefix=prefix):
                model = small_model(category_size)
                torch.save({prefix + name: value for name, value in model.state_dict().items()}, self.path)
                category = torch.eye(4)[:1] if category_size else None
                with torch.no_grad():
                    expected = model(*clip, category)
                    found = load_checkpoint(self.path).eval()(*clip, category)
                self.assertTrue(torch.equal(expected, found))

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_checkpoint(self.path)

    def test_training_goes_on_from_a_checkpoint(self):
        saved, model = small_model(), small_model()
        torch.save(saved.state_dict(), self.path)
        with contextlib.redirect_stdout(io.StringIO()):
            _continue_from_checkpoint(model, self.path, "cpu")
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, saved.state_dict()[name]), name)

    def test_checkpoint_of_another_size_changes_nothing(self):
        torch.save(small_model(category_size=4).state_dict(), self.path)
        model = small_model()
        before = {name: value.clone() for name, value in model.state_dict().items()}
        with contextlib.redirect_stdout(io.StringIO()):
            _continue_from_checkpoint(model, self.path, "cpu")
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)


class BlendTest(unittest.TestCase):
    def test_ends_of_a_blend_are_the_clips_themselves(self):
        torch.manual_seed(0)
        model, long, short = small_model(), inputs(9), inputs(4)
        with torch.no_grad():
            a, b = model.encode(*long), model.encode(*short)
            torch.testing.assert_close(decode_blend(model, a, b, 0.0), model(*long)[0], atol=1e-5, rtol=0)
            repeated = decode_blend(model, a, b, 1.0)
            torch.testing.assert_close(repeated[:4], model(*short)[0], atol=1e-5, rtol=0)
        self.assertEqual(repeated.shape, (9, 24))

    def test_short_clip_repeats_at_its_own_pace(self):
        clip = torch.arange(3.0).view(1, 3, 1)
        self.assertEqual(loop_to_length(clip, 7).flatten().tolist(), [0, 1, 2, 0, 1, 2, 0])

    def test_blend_goes_along_the_circle(self):
        half = slerp(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]), 0.5)
        torch.testing.assert_close(half, torch.full((2,), 0.5 ** 0.5))

    def test_blend_of_the_same_direction(self):
        """Here the usual formula would divide by zero."""
        torch.testing.assert_close(
            slerp(torch.tensor([1.0, 1.0]), torch.tensor([3.0, 3.0]), 0.25), torch.tensor([1.5, 1.5]))
