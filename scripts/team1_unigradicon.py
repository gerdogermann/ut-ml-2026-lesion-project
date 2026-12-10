"""Team 1 step 5: pretrained deformable registration with uniGradICON (Tian et al., MICCAI 2024), no training.

Usage: PYTHONPATH=src python scripts/team1_unigradicon.py RAW TEAM1_DIR [--io-iterations None] [--patients P1,P2]
           [--shard K/N] [--prealign TRANSFORMS_DIR [--margin 20]]
Per scan pair runs `unigradicon-register` with fixed = BL and moving = FU, caches the transform in
TEAM1_DIR/transforms/<pid>_<bl>_<fu>_ugi_io<N>.hdf5, then moves every BL lesion centre with it and writes
TEAM1_DIR/centres/ugi_io<N>.csv. The transform maps fixed (BL) points to moving (FU) points, as in SimpleITK.
--io-iterations: instance optimisation steps per pair on top of the network (None = network only; try 50 as the
second run, slower but usually more accurate). Check the flag names once with `unigradicon-register --help`.
Check once that this beats affine on train; if it is far worse, the direction is flipped.
--shard K/N: register only every N-th pair starting at K and write no centres file, so N jobs on N GPUs share a
slow run (IO=50: ~6 min per pair). A last run without --shard then finds every transform cached and writes the file.
--prealign: Option 2 of reports/Window placement alternatives.md (src/lesionloc/prealign.py). Move FU onto the BL
grid with the cached affine TRANSFORMS_DIR/<pid>_<bl>_<fu>_affine.h5 (scripts/team1_register.py), crop both to the BL
slices FU covers plus --margin mm, register that pair, and map BL -> FU as affine(ugi(p)). The method is then
ugi_crop_io<N>; a <transform>.json next to each transform keeps the crop. A lesion outside the crop (or a pair
where FU covers no BL slice) keeps its affine point. Also writes TEAM1_DIR/ugi_crop_io<N>_info.csv per lesion.
Needs a GPU and its own venv (see scripts/unigradicon.sbatch).
"""
import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import itk
import numpy as np
import pandas as pd
import SimpleITK as sitk

from lesionloc.prealign import grid_of, inside, prealign_crop
from lesionloc.team1 import XYZ, cols, pairs, read_lesions, scan_path


def read(tf):
    """The cached transform list, or None if missing or unreadable (then it is deleted and redone)."""
    if not tf.exists():
        return None
    try:
        return itk.transformread(str(tf))
    except RuntimeError:
        tf.unlink()
        return None


def register(fixed, moving, tf, io_iterations):
    """unigradicon-register fixed -> moving into `tf`; True on success. Written to a temp name, renamed only once
    complete: a job killed by its time limit leaves no half-written transform behind."""
    tmp = tf.with_name(tf.stem + ".tmp.hdf5")
    cmd = ["unigradicon-register", f"--fixed={fixed}", "--fixed_modality=ct", f"--moving={moving}",
           "--moving_modality=ct", f"--transform_out={tmp}", f"--io_iterations={io_iterations}"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode or not tmp.exists():
        print("unigradicon-register failed:", r.stderr[-2000:], flush=True)
        return False
    tmp.replace(tf)
    return True


def crop_and_register(a, pid, ib, ifu, aff, tf, meta):
    """Option 2: pre-align and crop, then register the crop. Writes `meta` (crop info + crop grid) first, so a
    cached transform always has its crop. Returns False if registration failed."""
    fixed = sitk.ReadImage(str(scan_path(a.raw, pid, "BL", ib)))
    moving = sitk.ReadImage(str(scan_path(a.raw, pid, "FU", ifu)))
    fc, mc, info = prealign_crop(fixed, moving, aff, margin_mm=a.margin)
    if fc is None:
        meta.write_text(json.dumps(dict(info=info, grid=None)))
        return True  # nothing to register: every lesion keeps its affine point
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
        f, m = Path(d) / "fixed.nii", Path(d) / "moving.nii"  # uncompressed: gzip of a whole-body CT is slow
        sitk.WriteImage(fc, str(f))
        sitk.WriteImage(mc, str(m))
        meta.write_text(json.dumps(dict(info=info, grid=grid_of(fc))))
        return register(f, m, tf, a.io_iterations)


def crop_points(a, pid, ib, ifu, aff, tf, bl):
    """FU points affine(ugi(p)) for BL points `bl` with the cropped registration (cached in `tf` + its .json), the
    affine point for points outside the crop. Returns (points, in_crop, crop info), or None if registration failed."""
    meta = tf.with_suffix(".json")
    m = json.loads(meta.read_text()) if meta.exists() else None
    txs = read(tf) if m and m["grid"] else None
    if m is None or (m["grid"] and txs is None):  # not done yet, or the transform is missing / unreadable
        if not crop_and_register(a, pid, ib, ifu, aff, tf, meta):
            return None
        m = json.loads(meta.read_text())
        txs = read(tf) if m["grid"] else None
    ok = inside(m["grid"], bl) if m["grid"] else np.zeros(len(bl), bool)
    if m["grid"]:
        assert len(txs) == 1, f"{tf}: expected one (composite) transform, got {len(txs)}"
    pts = [aff.TransformPoint(tuple(float(v) for v in (txs[0].TransformPoint(p) if k else p)))
           for p, k in zip(bl.tolist(), ok)]
    return pts, ok, m["info"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out", help="TEAM1_DIR with lesions.csv")
    ap.add_argument("--io-iterations", default="None")
    ap.add_argument("--patients", default="", help="comma-separated subset, for a quick check")
    ap.add_argument("--shard", default="", help="K/N: every N-th pair from K, no centres file")
    ap.add_argument("--prealign", default="", help="dir with <pid>_<bl>_<fu>_affine.h5: Option 2 crop")
    ap.add_argument("--margin", type=float, default=20.0, help="mm kept beyond the covered slices (--prealign)")
    a = ap.parse_args()
    out = Path(a.out)
    name = f"ugi_{'crop_' if a.prealign else ''}io{a.io_iterations}"
    (out / "transforms").mkdir(parents=True, exist_ok=True)
    (out / "centres").mkdir(parents=True, exist_ok=True)

    les = read_lesions(out / "lesions.csv")
    if a.patients:
        les = les[les["patient"].isin(a.patients.split(","))]
    groups = list(pairs(les))
    if a.shard:
        k, n = map(int, a.shard.split("/"))
        groups = groups[k::n]
    res, crop_rows, failed = [], [], 0
    for (pid, ib, ifu), g in groups:
        tf = out / "transforms" / f"{pid}_{ib:02d}_{ifu:02d}_{name}.hdf5"
        bl = g[cols("bl")].to_numpy(dtype=float)
        if a.prealign:
            aff_path = Path(a.prealign) / f"{pid}_{ib:02d}_{ifu:02d}_affine.h5"
            if not aff_path.exists():
                failed += 1
                print(pid, "FAILED no affine transform", aff_path, flush=True)
                continue
            aff = sitk.ReadTransform(str(aff_path))
            r = crop_points(a, pid, ib, ifu, aff, tf, bl)
            if r is None:
                failed += 1
                print(pid, "FAILED", flush=True)
                continue
            pts, ok, info = r
            crop_rows.append(pd.DataFrame(dict(patient=pid, lesion=g["lesion"].to_numpy(), in_crop=ok,
                                               covered_mm=info["covered_mm"], kept_mm=info["kept_mm"])))
        else:
            txs = read(tf)
            if txs is None:
                if not register(scan_path(a.raw, pid, "BL", ib), scan_path(a.raw, pid, "FU", ifu), tf,
                                a.io_iterations):
                    failed += 1
                    print(pid, "FAILED", flush=True)
                    continue
                txs = read(tf)
            assert len(txs) == 1, f"{tf}: expected one (composite) transform, got {len(txs)}"
            pts = [np.array(txs[0].TransformPoint([float(v) for v in p])) for p in bl]
        res.append(pd.DataFrame(np.asarray(pts, float), columns=XYZ).assign(patient=pid, lesion=g["lesion"].to_numpy()))
        print(pid, "ok", flush=True)
    print("pairs", len(groups), "failed", failed)
    if a.shard or not res:
        return
    if crop_rows:
        pd.concat(crop_rows).to_csv(out / f"{name}_info.csv", index=False, float_format="%.1f")
    pd.concat(res)[["patient", "lesion", *XYZ]].to_csv(out / "centres" / f"{name}.csv", index=False,
                                                        float_format="%.3f")


if __name__ == "__main__":
    main()
