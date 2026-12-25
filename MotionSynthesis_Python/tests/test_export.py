import contextlib
import importlib.util
import io
import shutil
import struct
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from data.actions import ACTIONS
from export import export_unity
from scripts import verify_onnx
from tests.small_character import FRAMES, small_model, write_character


class BytesFileTest(unittest.TestCase):
    def test_format_unity_reads(self):
        array = np.arange(6, dtype=np.float64).reshape(1, 2, 3)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "latents" / "clip.bytes"
            export_unity.save_bytes(array, path)
            data = path.read_bytes()
        self.assertEqual(struct.unpack("<4i", data[:16]), (3, 1, 2, 3))
        self.assertEqual(struct.unpack("<6f", data[16:]), (0, 1, 2, 3, 4, 5))


@unittest.skipUnless(importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"),
                     "needs onnx and onnxruntime")
class ExportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, folder)
        cls.model_dir, cls.data_dir = Path(folder) / "model", Path(folder) / "clips"
        write_character(cls.data_dir)
        torch.manual_seed(0)
        checkpoints = cls.model_dir / "checkpoints"
        checkpoints.mkdir(parents=True)
        for name in (*ACTIONS, "Categories"):
            model = small_model(category_size=4 if name == "Categories" else None)
            torch.save(model.state_dict(), checkpoints / f"best_model_{name}.pth")
        cls.exit_code, cls.printed = cls.run_quietly(export_unity)

    @classmethod
    def run_quietly(cls, script):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return script.main(cls.model_dir, cls.data_dir), printed.getvalue()

    def test_every_clip_matches(self):
        self.assertEqual(self.exit_code, 0, self.printed)
        self.assertIn("8/8 match", self.printed)

    def test_files_for_unity(self):
        self.assertEqual(sorted(path.name for path in (self.model_dir / "onnx").iterdir()),
                         sorted(f"decoder_{name}.onnx" for name in (*ACTIONS, "Categories")))
        for action in ACTIONS:
            for name in (action, f"Categories_{action}"):
                data = (self.model_dir / "latents" / f"{name}_expanded.bytes").read_bytes()
                self.assertEqual(struct.unpack("<4i", data[:16]), (3, 1, FRAMES[action], 16))
                self.assertEqual(len(data), 16 + 4 * FRAMES[action] * 16)

    def test_verify_script_accepts_the_files(self):
        exit_code, printed = self.run_quietly(verify_onnx)
        self.assertEqual(exit_code, 0, printed)

    def test_verify_script_notices_another_model(self):
        walk = self.model_dir / "onnx" / "decoder_Walk.onnx"
        original = walk.read_bytes()
        self.addCleanup(walk.write_bytes, original)
        shutil.copy(self.model_dir / "onnx" / "decoder_Jump.onnx", walk)
        exit_code, printed = self.run_quietly(verify_onnx)
        self.assertEqual(exit_code, 1)
        self.assertIn("7/8 passed", printed)

    def test_nothing_is_written_when_the_decoder_differs(self):
        with tempfile.TemporaryDirectory() as folder:
            model_dir = Path(folder)
            shutil.copytree(self.model_dir / "checkpoints", model_dir / "checkpoints")
            wrong = mock.patch.object(export_unity.DecoderWithRestPose, "forward",
                                      lambda self, latent, category=None: self.decoder(latent, category))
            with wrong, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(export_unity.main(model_dir, self.data_dir), 1)
            self.assertEqual([path.name for path in model_dir.iterdir()], ["checkpoints"])
