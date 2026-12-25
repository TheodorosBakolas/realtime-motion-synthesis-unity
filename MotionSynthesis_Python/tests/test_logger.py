import json
import os
import tempfile
import threading
import time
import unittest

from training.logger import LOG_NAMES, TrainingLogger, append_locked, log_run, per_vertex_l2


class LoggerTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def path(self, *names):
        return os.path.join(self.folder, *names)

    def lines(self, path):
        with open(path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle]

    def logger(self):
        return TrainingLogger(self.path("history"), self.path("plots"), "Walk & Jump", "Paladin")

    def test_one_line_per_epoch_with_one_count_for_both_phases(self):
        logger = self.logger()
        for phase in (1, 2):
            logger.log_epoch(phase=phase, lr=0.1, train_metrics=dict.fromkeys(LOG_NAMES, 2.0),
                             eval_metrics=dict.fromkeys(LOG_NAMES, 1.0))
        first, second = self.lines(logger.epoch_log_path)
        self.assertEqual((first["epoch"], first["phase"]), (1, 1))
        self.assertEqual((second["epoch"], second["phase"]), (2, 2))
        self.assertEqual((second["train_curvature"], second["eval_distper_global"]), (2.0, 1.0))
        self.assertTrue(logger.epoch_log_path.endswith("_Walk_Jump.jsonl"))

    def test_one_plot_per_metric(self):
        logger = self.logger()
        self.assertEqual(logger.write_plots(), [])
        for value in (3.0, 2.0):
            logger.log_epoch(phase=1, lr=0.1, train_metrics=dict.fromkeys(LOG_NAMES, value),
                             eval_metrics=dict.fromkeys(LOG_NAMES, value))
        plots = logger.write_plots(phase_boundary=1)
        self.assertEqual(len(plots), len(LOG_NAMES))
        for plot in plots:
            self.assertGreater(os.path.getsize(plot), 1000)

    def test_summary_of_a_run(self):
        history = self.path("new folder", "history.jsonl")
        log_run(history, {"action": "Walk"})
        log_run(history, {"action": "Jump"})
        self.assertEqual([line["action"] for line in self.lines(history)], ["Walk", "Jump"])
        self.assertIn("git_commit", self.lines(history)[0])

    def test_several_trainings_write_to_the_same_file(self):
        path = self.path("shared.jsonl")
        writers = [threading.Thread(target=append_locked, args=(path, json.dumps({"run": run})))
                   for run in range(8)]
        for writer in writers:
            writer.start()
        for writer in writers:
            writer.join()
        self.assertEqual(sorted(line["run"] for line in self.lines(path)), list(range(8)))
        self.assertEqual(os.listdir(self.folder), ["shared.jsonl"])

    def test_lock_left_behind_by_a_stopped_training(self):
        path = self.path("shared.jsonl")
        open(path + ".lock", "w").close()
        a_minute_ago = time.time() - 60
        os.utime(path + ".lock", (a_minute_ago, a_minute_ago))
        append_locked(path, "{}")
        self.assertEqual(self.lines(path), [{}])

    def test_distance_of_a_vertex(self):
        # 1 off in x, y and z: a squared error of 1 per number, a distance of the square root of 3.
        self.assertAlmostEqual(per_vertex_l2(1.0), 3 ** 0.5)
