"""The published models and the published clips, not the small character."""
import contextlib
import csv
import io
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import compute_pca_adequacy
import main
from scripts import verify_checkpoint_provenance


class DeployedModelTest(unittest.TestCase):
    def test_files_are_the_published_ones(self):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(verify_checkpoint_provenance.main(), 0, printed.getvalue())

    def test_changed_and_missing_files_are_noticed(self):
        published = verify_checkpoint_provenance.CHECKPOINTS_DIR
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as printed, \
                mock.patch.multiple(verify_checkpoint_provenance, CHECKPOINTS_DIR=Path(folder),
                                    MANIFEST=Path(folder) / "SHA256SUMS"):
            self.assertEqual(verify_checkpoint_provenance.main(), 1)
            shutil.copy(published / "SHA256SUMS", folder)
            (Path(folder) / "best_model_Walk.pth").write_bytes(b"something else")
            self.assertEqual(verify_checkpoint_provenance.main(), 1)
        self.assertIn("MISMATCH best_model_Walk.pth", printed.getvalue())
        self.assertIn("MISSING  best_model_Jump.pth", printed.getvalue())

    def test_results_in_the_readme(self):
        printed = io.StringIO()
        with mock.patch.object(sys, "argv", ["main.py", "evaluate"]), contextlib.redirect_stdout(printed):
            main.main()
        found = {name: float(distper) for name, distper in
                 re.findall(r"^(\w+)(?: \(.*\))?: DistPer=([\d.]+)%", printed.getvalue(), re.MULTILINE)}
        expected = {"Walk": 1.10, "Jump": 1.00, "Turn": 1.13, "LookOverShoulder": 1.61, "Categories": 1.38}
        self.assertEqual(set(found), set(expected))
        for name, distper in expected.items():
            self.assertAlmostEqual(found[name], distper, delta=0.02, msg=name)

    def test_table_about_the_pca(self):
        """The table in evidence/ is what the script gives for the published files."""
        def read(path):
            with open(path, encoding="utf-8", newline="") as handle:
                return {row["action"]: row for row in csv.DictReader(handle)}

        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            path = os.path.join(folder, "table.csv")
            compute_pca_adequacy.main(path)
            found, published = read(path), read(compute_pca_adequacy.OUT_CSV)
        self.assertEqual(set(found), set(published))
        for action, row in published.items():
            for column in ("frames", "K", "var_capt", "rmse", "max_vertex_l2"):
                self.assertAlmostEqual(float(found[action][column]), float(row[column]), places=6)
