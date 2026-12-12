"""Regression tests for coverage, pairing and patient-level resampling."""
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from scripts import team1_eval
    from scripts.team1_validation import KEY, METHODS, audit, paired_interval


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.les = pd.DataFrame(dict(patient=["001", "001", "002"], lesion=[1, 2, 1],
                                     split=["val", "val", "test"], has_propagated=[True, False, True],
                                     bl_x=100., bl_y=0., bl_z=0., fu_x=0., fu_y=0., fu_z=0.))
        self.centres = self.les[KEY].assign(x_mm=[4., 100., 1.], y_mm=0., z_mm=0.)

    def test_legacy_and_explicit_availability(self):
        for name, df in [("propagated.csv", self.centres),
                         ("renamed.csv", self.centres.assign(available=[True, False, True]))]:
            with patch.object(team1_eval, "read_centres", return_value=df):
                xyz, missing = team1_eval.predictions(self.les, Path(name))
            np.testing.assert_array_equal(missing, [False, True, False])
            np.testing.assert_allclose(xyz[:, 0], [4., 100., 1.])

    def test_partial_or_absent_point_uses_bl(self):
        df = self.centres.iloc[:2].copy()
        df.loc[0, "y_mm"] = np.inf
        with patch.object(team1_eval, "read_centres", return_value=df):
            xyz, missing = team1_eval.predictions(self.les, Path("hybrid.csv"))
        np.testing.assert_array_equal(missing, [True, False, True])
        np.testing.assert_array_equal(xyz[0], [100., 0., 0.])

    def test_duplicate_rows_are_rejected(self):
        with patch.object(team1_eval, "read_centres", return_value=pd.concat([self.centres, self.centres])):
            with self.assertRaises(pd.errors.MergeError):
                team1_eval.predictions(self.les, Path("propagated.csv"))

    def test_cli_reports_all_and_covered_on_requested_splits(self):
        for flags, n, missing, mean in [([], 2, 1, "52.00"), (["--covered"], 1, 0, "4.00")]:
            out = StringIO()
            args = ["team1_eval.py", "lesions.csv", "propagated.csv", *flags]
            with (patch.object(sys, "argv", args), patch.object(team1_eval, "read_lesions", return_value=self.les),
                  patch.object(team1_eval, "read_centres", return_value=self.centres), redirect_stdout(out)):
                team1_eval.main()
            self.assertIn(f"| val | propagated | {n} | {missing} | {mean} |", out.getvalue())
            if flags:
                self.assertIn("1 of 2 lesions", out.getvalue())


class PairingTests(unittest.TestCase):
    def setUp(self):
        self.ann = pd.DataFrame(dict(patient=["001"], lesion=[2], cog_propagated=["1 2 3"])).set_index(KEY)
        self.pred = pd.DataFrame(dict(patient="001", lesion=2, split="val", method=METHODS, status="ok",
                                     has_propagated=True, pred_x=3., pred_y=4., pred_z=0.,
                                     true_x=0., true_y=0., true_z=0.))

    def test_distances_recomputed(self):
        errors, fallback, available = audit(self.pred.assign(error_mm=999), self.ann)
        np.testing.assert_array_equal(errors.to_numpy(), [[5, 5, 5]])
        self.assertFalse(fallback.any().any())
        self.assertTrue(available.all())

    def test_invalid_cohorts_and_geometry(self):
        cases = [self.pred.iloc[:2], pd.concat([self.pred, self.pred.iloc[:1]]),
                 self.pred.assign(split="test"), self.pred.assign(has_propagated=False),
                 self.pred.assign(status=["fallback", "ok", "ok"]), self.pred.assign(true_z=[1, 0, 0]), self.pred.assign(pred_y=np.inf)]
        for df in cases:
            with self.subTest(), self.assertRaises(ValueError):
                audit(df, self.ann)

    def test_whole_patients_resampled_together(self):
        # The two patients have equal mean gain even though their individual lesions differ.
        idx = pd.MultiIndex.from_tuples([("p", 1), ("p", 2), ("q", 1)], names=KEY)
        np.testing.assert_allclose(paired_interval(pd.Series([0., 4., 2.], index=idx)), [2., 2.])
