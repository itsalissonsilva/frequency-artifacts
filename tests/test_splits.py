"""Check the independent subject groups and the identities behind every score."""

import unittest
from collections import Counter

from extract import COLUMNS, assign_splits
from verify import read_scores, select

STUDY = ("airplane", "bird", "boat", "bus", "cow", "dog")
CONFIRMATION = ("bicycle", "chair")
FRESH = ("car", "sheep", "sofa", "train")


class SplitBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = read_scores("predictions.csv")
        cls.confirmation = read_scores("confirmation.csv")
        cls.scores = read_scores("vit-scores.csv")
        cls.fresh = select(cls.scores, "fresh")

    def test_split_assignment_survives_reversing_archive_order(self):
        # Mask the recorded split so that an unassigned example cannot pass by default.
        rows = [[row[key] if key != "split" else "" for key in COLUMNS] for row in self.study]
        rows.reverse()
        assign_splits(rows)
        for computed, saved in zip(rows, reversed(self.study), strict=True):
            self.assertEqual(computed[0], saved["member"])
            self.assertEqual(computed[4], saved["split"], saved["member"])

    def test_counts_within_each_subject_and_class(self):
        counts = Counter((r["category"], r["label"], r["split"]) for r in self.study)
        expected = {
            (category, label, split): count
            for category in STUDY
            for label in ("0", "1")
            for split, count in (("train", 120), ("validation", 40), ("test", 40))
        }
        for subject, generated in (("cat", 600), ("horse", 400)):
            expected[subject, "0", "unseen"] = 200
            expected[subject, "1", "unseen"] = generated
        self.assertEqual(counts, expected)
        for rows, subjects in ((self.confirmation, CONFIRMATION), (self.fresh, FRESH)):
            self.assertEqual(
                Counter((r["member"].split("/")[1], r["label"]) for r in rows),
                {(s, label): 200 for s in subjects for label in ("0", "1")},
            )

    def test_distinct_originals_and_matching_evaluation_rows(self):
        originals = self.study + self.confirmation + self.fresh
        self.assertEqual(len(originals), 6200)
        for key in ("member", "pixel_sha256"):
            self.assertEqual(len({r[key] for r in originals}), 6200)
        for row in originals:
            self.assertRegex(row["pixel_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(row["label"], "1" if "/1_fake/" in row["member"] else "0")

        expected = {
            r["member"]: (r["pixel_sha256"], r["label"], r.get("split", "confirmation"))
            for r in originals
            if r.get("split") not in {"train", "validation"}
        }
        observed = {r["member"]: (r["pixel_sha256"], r["label"], r["split"]) for r in self.scores}
        self.assertEqual(len(self.scores), 4280)
        self.assertEqual(len(observed), len(self.scores))
        self.assertEqual(observed, expected)

    def test_generator_comparisons_reuse_only_the_photographs(self):
        for subject, generators in (
            ("cat", ("progan", "stylegan", "stylegan2")),
            ("horse", ("progan", "stylegan2")),
        ):
            photos = {
                r["member"] for r in self.study if r["category"] == subject and r["label"] == "0"
            }
            self.assertEqual(len(photos), 200)
            for generator in generators:
                sample = select(self.scores, f"{subject}/{generator}")
                self.assertEqual(len(sample), 400)
                self.assertEqual({r["member"] for r in sample if r["label"] == "0"}, photos)
                for row in sample:
                    if row["label"] == "1":
                        self.assertTrue(row["member"].startswith(f"{generator}/{subject}/1_fake/"))
