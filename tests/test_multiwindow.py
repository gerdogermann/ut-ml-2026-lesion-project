"""Option 3c rules (src/lesionloc/multiwindow.py) and scripts/multi_window.py on synthetic joint runs."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lesionloc.multiwindow import agree, medoid, min_spread

ROOT = Path(__file__).resolve().parents[1]


def test_min_spread_ignores_nan():
    pts = np.array([[[0, 0, 0], [10, 0, 0], [20, 0, 0]]], float)
    p, k = min_spread(pts, np.array([[np.nan, 2.0, 1.0]]))
    assert k.tolist() == [2] and p.tolist() == [[20, 0, 0]]


def test_agree_takes_mean_of_largest_group_else_min_spread():
    pts = np.array([
        [[0, 0, 0], [3, 0, 0], [40, 0, 0]],      # two agree within 5 mm: their mean
        [[0, 0, 0], [20, 0, 0], [40, 0, 0]],     # no agreement: min spread (index 1)
        [[0, 0, 0], [2, 0, 0], [4, 0, 0]],       # all three near the middle one: mean of all
    ], float)
    spr = np.array([[1.0, 1.0, 0.1], [3.0, 1.0, 2.0], [1.0, 1.0, 1.0]])
    p, size = agree(pts, spr, radius=5.0)
    np.testing.assert_allclose(p, [[1.5, 0, 0], [20, 0, 0], [2, 0, 0]])
    assert size.tolist() == [2, 1, 3]


def test_agree_tie_goes_to_lower_spread_group():
    pts = np.array([[[0, 0, 0], [4, 0, 0], [100, 0, 0], [103, 0, 0]]], float)
    p, size = agree(pts, np.array([[5.0, 5.0, 1.0, 1.0]]), radius=5.0)
    np.testing.assert_allclose(p, [[101.5, 0, 0]])
    assert size.tolist() == [2]


def test_medoid():
    pts = np.array([[[0, 0, 0], [1, 0, 0], [50, 0, 0]], [[0, 0, 0], [10, 0, 0], [0, 0, 0]]], float)
    p, k = medoid(pts, np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 0.5]]))
    assert k.tolist() == [1, 2]                  # second row: 0 and 2 tie, 2 has the lower spread


def fake_run(path, truth, preds, spreads, centres):
    rows = []
    for i, (t, p, s, c) in enumerate(zip(truth, preds, spreads, centres)):
        for method in ("hybrid", "hybrid_tta"):
            rows.append(dict(patient=f"p{i % 3}", lesion=i, split="val", method=method, status="ok",
                             pred_x=p[0], pred_y=p[1], pred_z=p[2], true_x=t[0], true_y=t[1], true_z=t[2],
                             centre_x=c[0], centre_y=c[1], centre_z=c[2], spread=s,
                             error_mm=float(np.linalg.norm(np.subtract(p, t)))))
    pd.DataFrame(rows).to_csv(path, index=False)


def test_script_end_to_end(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(0)
    n = 12
    truth = rng.normal(0, 50, (n, 3))
    good = truth + rng.normal(0, 0.5, (n, 3))
    bad = truth + 30
    # run A is right on even lesions, run B on odd ones; C always right but noisy; spreads favour the right one
    a = np.where((np.arange(n) % 2 == 0)[:, None], good, bad)
    b = np.where((np.arange(n) % 2 == 1)[:, None], good + 0.5, bad - 60)
    c = truth + rng.normal(0, 0.5, (n, 3))
    sa = np.where(np.arange(n) % 2 == 0, 0.5, 5.0)
    fake_run(tmp_path / "a.csv", truth, a, sa, a)
    fake_run(tmp_path / "b.csv", truth, b, 10 - sa, b)
    fake_run(tmp_path / "c.csv", truth, c, np.full(n, 3.0), c)
    spec = importlib.util.spec_from_file_location("mw", ROOT / "scripts" / "multi_window.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", ["x", "--run", f"A={tmp_path / 'a.csv'}", "--run", f"B={tmp_path / 'b.csv'}",
                                      "--run", f"C={tmp_path / 'c.csv'}", "--out", str(tmp_path / "o"),
                                      "--boot", "200"])
    mod.main()
    out = capsys.readouterr().out
    assert "### Windows: A, B" in out and "### Windows: A, B, C" in out and "B, C" not in out.split("###")[1]
    res = pd.read_csv(tmp_path / "o" / "multi_window_lesions.csv")
    assert len(res) == n
    assert res["err_oracle"].max() < 8                      # one window is always near
    assert res["err_best_spread"].mean() < res["err_A"].mean()
    assert np.isnan(res["peak_A"]).all()                    # old runs have no confidence columns
    assert (res["agree_size"] >= 2).all()                    # C agrees with the right one of A / B
    assert res["err_agree_5"].mean() < 6


def test_confidence_rules(tmp_path, monkeypatch, capsys):
    n = 6
    truth = np.zeros((n, 3))
    right, wrong = truth + 1, truth + 40
    rows = []
    for name, pts, mass in (("A", np.where((np.arange(n) < 3)[:, None], right, wrong), np.r_[.9, .9, .9, .2, .2, .2]),
                            ("B", np.where((np.arange(n) >= 3)[:, None], right, wrong), np.r_[.2, .2, .2, .9, .9, .9])):
        fake_run(tmp_path / f"{name}.csv", truth, pts, np.full(n, 1.0), pts)
        d = pd.read_csv(tmp_path / f"{name}.csv")
        d["peak"] = np.repeat(mass, 2) / 2
        d["mass"] = np.repeat(mass, 2)
        d.to_csv(tmp_path / f"{name}.csv", index=False)
    spec = importlib.util.spec_from_file_location("mw3", ROOT / "scripts" / "multi_window.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", ["x", "--run", f"A={tmp_path / 'A.csv'}", "--run", f"B={tmp_path / 'B.csv'}",
                                      "--score", "mass", "--out", str(tmp_path / "o"), "--boot", "100"])
    mod.main()
    res = pd.read_csv(tmp_path / "o" / "multi_window_lesions.csv")
    np.testing.assert_allclose(res["err_best_mass"], np.sqrt(3), atol=1e-3)   # always the confident, right window
    np.testing.assert_allclose(res["err_best_peak"], np.sqrt(3), atol=1e-3)
    np.testing.assert_allclose(res["err_medoid"], np.sqrt(3), atol=1e-3)      # 2 windows tie on distance: mass decides


def test_script_rejects_different_lesion_sets(tmp_path, monkeypatch):
    truth = np.zeros((4, 3))
    fake_run(tmp_path / "a.csv", truth, truth, np.ones(4), truth)
    fake_run(tmp_path / "b.csv", truth[:3], truth[:3], np.ones(3), truth[:3])
    spec = importlib.util.spec_from_file_location("mw2", ROOT / "scripts" / "multi_window.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", ["x", "--run", f"A={tmp_path / 'a.csv'}", "--run", f"B={tmp_path / 'b.csv'}"])
    with pytest.raises(AssertionError):
        mod.main()
