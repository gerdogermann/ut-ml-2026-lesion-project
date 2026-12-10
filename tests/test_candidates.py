import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

from lesionloc.candidates import (bounds_mm, coord_median, edge_distance, geometric_median, medoid, support,
                                  z_overlap)

REPO = Path(__file__).resolve().parents[1]


def test_combinations_ignore_one_outlier_and_missing():
    nan = [np.nan] * 3
    pts = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0], [300, 300, 300]],   # one method far off
                    [[5, 5, 5], nan, nan, nan],                            # one candidate only
                    [nan, nan, nan, nan]], float)                          # none
    gm = geometric_median(pts)
    assert np.linalg.norm(gm[0]) < 1.5 and np.allclose(gm[1], 5) and np.isnan(gm[2]).all()
    assert np.allclose(coord_median(pts)[0], [0.5, 0.5, 0])
    mi = medoid(pts)
    assert mi[0] in (0, 1, 2) and mi[1] == 0 and mi[2] == -1
    assert support(pts, gm, 5.0).tolist() == [3, 1, 0]


def test_geometric_median_matches_brute_force():
    rng = np.random.default_rng(1)
    p = rng.normal(0, 20, (1, 6, 3))
    gm = geometric_median(p)[0]
    cost = lambda y: np.linalg.norm(p[0] - y, axis=1).sum()
    assert all(cost(gm) <= cost(gm + d) + 1e-6 for d in rng.normal(0, 0.5, (200, 3)))


def test_bounds_overlap_edge_with_flipped_axes():
    img = sitk.Image([10, 20, 50], sitk.sitkUInt8)
    img.SetSpacing([1.0, 1.0, 2.0])
    img.SetOrigin([0.0, 0.0, 100.0])
    img.SetDirection([-1, 0, 0, 0, -1, 0, 0, 0, -1])  # every axis reversed
    b = bounds_mm(img)
    assert np.allclose(b, [[-9.5, -19.5, 1.0], [0.5, 0.5, 101.0]])
    other = np.array([[0, 0, 51.0], [0, 0, 251.0]])  # 200 mm long, starts 50 mm into the first scan
    assert np.allclose(z_overlap(b, other), (50.0, 0.5))
    assert np.allclose(z_overlap(b, other, shift_z=50.0), (100.0, 1.0))
    assert edge_distance([-5, -10, 3.0], b) == 2.0 and edge_distance([-5, -10, -3.0], b) < 0


def _write_scan(path, z_origin, nz):
    img = sitk.Image([8, 8, nz], sitk.sitkInt16)
    img.SetSpacing([50.0, 50.0, 5.0])
    img.SetOrigin([-200.0, -200.0, z_origin])
    sitk.WriteImage(img, str(path))


def test_script_end_to_end(tmp_path):
    raw, t1 = tmp_path / "raw", tmp_path / "team1"
    (raw / "inputsTr").mkdir(parents=True)
    (t1 / "centres").mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows, cands = [], {m: [] for m in ("local", "affine", "ugi_io50", "organ_affine_k4", "organ_affine_k8")}
    for p, split in (("p1", "train"), ("p2", "val")):
        _write_scan(raw / "inputsTr" / f"{p}_BL_img_00.nii.gz", -400.0, 160)   # 800 mm
        _write_scan(raw / "inputsTr" / f"{p}_FU_img_00.nii.gz", 600.0, 80)     # 400 mm, other coordinates
        for lesion in range(1, 7):
            bl = rng.uniform(-100, 100, 3)
            fu = bl + [0, 0, 1000.0]
            rows.append(dict(patient=p, lesion=lesion, split=split, img_id_bl=0, img_id_fu=0, lesion_type="Lung",
                             volume_bl=1.0, **dict(zip(["bl_x", "bl_y", "bl_z"], bl)),
                             **dict(zip(["fu_x", "fu_y", "fu_z"], fu))))
            far = lesion <= 2  # ugi fails on two lesions per patient
            for m, off in (("local", 12), ("affine", 15), ("ugi_io50", 80 if far else 2),
                           ("organ_affine_k4", 30), ("organ_affine_k8", 9)):
                cands[m].append(dict(patient=p, lesion=lesion, **dict(zip(["x_mm", "y_mm", "z_mm"],
                                                                           fu + rng.normal(0, 1, 3) + [off, 0, 0]))))
    pd.DataFrame(rows).to_csv(t1 / "lesions.csv", index=False)
    for m, c in cands.items():
        pd.DataFrame(c[1:] if m == "affine" else c).to_csv(t1 / "centres" / f"{m}.csv", index=False)  # one missing
    pd.DataFrame(cands["local"]).to_csv(t1 / "centres" / "propagated.csv", index=False)  # never a candidate

    r = subprocess.run([sys.executable, str(REPO / "scripts" / "team1_oracle.py"), str(t1), "--raw", str(raw),
                        "--out", str(tmp_path / "out")], capture_output=True, text=True,
                       env={"PYTHONPATH": str(REPO / "src"), "PATH": ""})
    assert r.returncode == 0, r.stderr
    assert "kept organ_affine_k8 of 2" in r.stdout and "propagated" not in r.stdout.split("\n")[1]
    df = pd.read_csv(tmp_path / "out" / "oracle_lesions.csv", dtype={"patient": str})
    assert len(df) == 12 and df.err_affine.isna().sum() == 1
    far = df.lesion <= 2
    assert (df.err_hybrid[far] > 10).all() and (df.err_hybrid[~far] < 5).all()  # gate fell back to local
    assert (df.err_oracle <= df.err_hybrid + 1e-9).all() and (df.err_oracle[far] < 12).all()
    assert (df.best_method[far] == "organ_affine_k8").all()
    # BL is moved by the affine (else local) z offset, which carries ~1 mm of candidate noise
    assert np.allclose(df.z_shared_frac, 1.0, atol=0.01) and np.allclose(df.z_len_ratio, 2.0)
    assert "ugi_io50 failures (> 25 mm): 2 of 6" in r.stdout

    # val only: organ_affine is still chosen on the train rows
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "team1_oracle.py"), str(t1), "--splits", "val",
                        "--out", str(tmp_path / "out_val")], capture_output=True, text=True,
                       env={"PYTHONPATH": str(REPO / "src"), "PATH": ""})
    assert r.returncode == 0, r.stderr
    assert "kept organ_affine_k8 of 2" in r.stdout and "## train" not in r.stdout
    assert len(pd.read_csv(tmp_path / "out_val" / "oracle_lesions.csv")) == 6
