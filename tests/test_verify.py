"""Reproduce the reported scores and reject mismatched probabilities."""

import io
import unittest
from contextlib import redirect_stdout

import verify


class RecordedScores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = verify.read_scores("vit-scores.csv")
        cls.reports = verify.report("vit-results.json")["metrics"]

    def test_all_saved_metrics(self):
        with redirect_stdout(io.StringIO()):
            verify.main()

    def test_ordered_errors_on_the_same_images(self):
        fresh = verify.select(self.rows, "fresh")
        for suffix, fp, fn in (
            ("", 2, 10),
            ("-q90", 202, 531),
            ("-q70", 110, 708),
            ("-q50", 54, 773),
        ):
            with self.subTest(suffix=suffix):
                m = verify.metrics(fresh, "ordered" + suffix)
                self.assertEqual((m["n"], m["fp"], m["fn"]), (1600, fp, fn))
        with redirect_stdout(io.StringIO()):
            changes = verify.check_jpeg(self.rows, self.reports)
        self.assertEqual(changes, [(90, 725, 4), (70, 807, 1), (50, 817, 2)])

    def test_seed_mismatch_even_if_decision_is_unchanged(self):
        row = {
            "member": "example.png",
            "ordered-17": "0.6",
            "ordered-29": "0.7",
            "ordered-43": "0.8",
            "ordered": "0.75",
        }
        with self.assertRaisesRegex(ValueError, "Seed mean differs"):
            verify.check_mean(row, "ordered")

    def test_jpeg_score_outside_the_four_subjects(self):
        rows = self.rows.copy()
        i = next(i for i, row in enumerate(rows) if row["split"] == "test")
        rows[i] = {**rows[i], "ordered-q90": "0.7"}
        with self.assertRaisesRegex(ValueError, "Unexpected JPEG score"):
            verify.check_jpeg(rows, self.reports)

    def test_baseline_jpeg_mismatch(self):
        report = verify.report("confirmation.json")["periodic"]["all"]
        report["70"]["fn"] += 1
        rows = verify.read_scores("confirmation.csv")
        with self.assertRaisesRegex(ValueError, "periodic_70 fn"):
            verify.check_baseline(rows, "all", "periodic", report, show=False)

    def test_cutoff_and_auc_ties(self):
        tied = [{"label": label, "p": "0.5"} for label in ("0", "1")]
        m = verify.metrics(tied, "p")
        self.assertEqual((m["fp"], m["tp"], m["auc"]), (1, 1, 0.5))
