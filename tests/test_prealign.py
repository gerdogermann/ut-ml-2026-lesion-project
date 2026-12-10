"""Option 2 pre-align and crop (src/lesionloc/prealign.py) and its use in scripts/team1_unigradicon.py --prealign."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk

from lesionloc.prealign import AIR, grid_of, inside, prealign_crop, z_axis

ROOT = Path(__file__).resolve().parents[1]


def ramp(size, spacing, origin, direction=None):
    """An image whose value is the patient z (mm) at each voxel, so a correct resampling is easy to check."""
    img = sitk.Image(size, sitk.sitkFloat32)
    img.SetSpacing(spacing)
    img.SetOrigin(origin)
    if direction is not None:
        img.SetDirection(direction)
    k, j, i = np.meshgrid(*[np.arange(n) for n in size[::-1]], indexing="ij")
    d = np.array(img.GetDirection()).reshape(3, 3)
    z = origin[2] + d[2, 0] * i * spacing[0] + d[2, 1] * j * spacing[1] + d[2, 2] * k * spacing[2]
    out = sitk.GetImageFromArray(z.astype(np.float32))
    out.CopyInformation(img)
    return out


def test_crop_keeps_covered_slices_plus_margin():
    fixed = ramp((8, 8, 100), (4.0, 4.0, 5.0), (0.0, 0.0, 0.0))        # BL: z 0 .. 495 mm
    moving = ramp((8, 8, 40), (4.0, 4.0, 5.0), (0.0, 0.0, 1000.0))     # FU: z 1000 .. 1195 mm
    aff = sitk.TranslationTransform(3, (0.0, 0.0, 800.0))              # BL z -> FU z + 800: FU covers BL 200..395
    fc, mc, info = prealign_crop(fixed, moving, aff, margin_mm=20.0)
    assert info["axis"] == 2
    assert (info["lo"], info["hi"]) == (40 - 4, 79 + 4)                # covered slices 40..79, 4 slices of margin
    assert info["covered_mm"] == pytest.approx(200.0) and info["kept_mm"] == pytest.approx(240.0)
    assert fc.GetSize() == mc.GetSize() == (8, 8, 48)
    assert fc.GetOrigin() == mc.GetOrigin() and fc.GetOrigin()[2] == pytest.approx(180.0)
    assert fc.GetPixelID() == mc.GetPixelID() == sitk.sitkInt16
    m, f = sitk.GetArrayFromImage(mc), sitk.GetArrayFromImage(fc)
    assert np.all(m[:4] == AIR) and np.all(m[-4:] == AIR)               # margin slices are outside FU: air
    np.testing.assert_allclose(m[4:-4], f[4:-4] + 800, atol=1)          # FU value at affine(p) = BL z + 800


def test_short_bl_needs_no_crop_and_far_affine_gives_none():
    fixed = ramp((6, 6, 20), (4.0, 4.0, 5.0), (0.0, 0.0, 300.0))
    moving = ramp((6, 6, 200), (4.0, 4.0, 5.0), (0.0, 0.0, 0.0))       # FU (whole body) covers all of BL
    fc, mc, info = prealign_crop(fixed, moving, sitk.TranslationTransform(3, (0.0, 0.0, 0.0)))
    assert (info["lo"], info["hi"]) == (0, 19) and fc.GetSize() == (6, 6, 20)
    fc, mc, info = prealign_crop(fixed, moving, sitk.TranslationTransform(3, (0.0, 0.0, 5000.0)))
    assert fc is None and mc is None and info["lo"] == -1


def test_partial_field_of_view_still_counts_and_flipped_z():
    flip = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0)
    fixed = ramp((10, 10, 50), (4.0, 4.0, 5.0), (0.0, 0.0, 245.0), flip)  # z from 245 down to 0
    moving = ramp((6, 10, 20), (4.0, 4.0, 5.0), (0.0, 0.0, 100.0))        # FU: 60% of x, z 100 .. 195
    fc, mc, info = prealign_crop(fixed, moving, sitk.TranslationTransform(3, (0.0, 0.0, 0.0)), margin_mm=0.0)
    lo_z, hi_z = 245 - 5 * info["hi"], 245 - 5 * info["lo"]
    assert (lo_z, hi_z) == (100, 195)


def test_z_axis_follows_direction():
    img = sitk.Image((4, 5, 6), sitk.sitkInt16)
    img.SetDirection((0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0))     # index axis j runs along patient z
    assert z_axis(img) == 1


def test_inside():
    img = sitk.Image((10, 10, 10), sitk.sitkInt16)
    img.SetSpacing((2.0, 2.0, 2.0))
    img.SetOrigin((10.0, 0.0, 0.0))
    g = grid_of(img)
    json.dumps(g)
    pts = [[10.0, 0.0, 0.0], [28.9, 18.9, 18.9], [9.0, 0.0, 0.0], [10.0, 0.0, 19.5]]
    assert inside(g, pts).tolist() == [True, True, True, False]


def load_script(monkeypatch):
    """scripts/team1_unigradicon.py with a stub itk module (itk is only in the cluster's uniGradICON venv)."""
    monkeypatch.setitem(sys.modules, "itk", types.ModuleType("itk"))
    spec = importlib.util.spec_from_file_location("t1ugi", ROOT / "scripts" / "team1_unigradicon.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Shift:
    """Stand-in for the uniGradICON ITK transform: adds a fixed vector."""

    def __init__(self, v):
        self.v = np.asarray(v, float)

    def TransformPoint(self, p):
        return list(np.asarray(p, float) + self.v)


def test_script_composes_affine_after_ugi_and_caches(monkeypatch, tmp_path):
    mod = load_script(monkeypatch)
    raw = tmp_path / "raw" / "inputsTr"
    raw.mkdir(parents=True)
    sitk.WriteImage(ramp((8, 8, 100), (4.0, 4.0, 5.0), (0.0, 0.0, 0.0)), str(raw / "p1_BL_img_00.nii.gz"))
    sitk.WriteImage(ramp((8, 8, 40), (4.0, 4.0, 5.0), (0.0, 0.0, 1000.0)), str(raw / "p1_FU_img_01.nii.gz"))
    calls = []

    def fake_register(fixed, moving, tf, io):
        f, m = sitk.ReadImage(str(fixed)), sitk.ReadImage(str(moving))
        assert f.GetSize() == m.GetSize() == (8, 8, 48)
        calls.append(tf)
        Path(tf).write_text("x")
        return True

    monkeypatch.setattr(mod, "register", fake_register)
    monkeypatch.setattr(mod, "read", lambda tf: [Shift([1.0, 2.0, 3.0])] if Path(tf).exists() else None)
    a = types.SimpleNamespace(raw=str(tmp_path / "raw"), margin=20.0, io_iterations="50")
    aff = sitk.TranslationTransform(3, (0.0, 0.0, 800.0))
    tf = tmp_path / "p1_00_01_ugi_crop_io50.hdf5"
    bl = np.array([[10.0, 10.0, 250.0], [10.0, 10.0, 30.0]])          # second lesion is outside the crop
    pts, ok, info = mod.crop_points(a, "p1", 0, 1, aff, tf, bl)
    assert ok.tolist() == [True, False]
    np.testing.assert_allclose(pts[0], [11.0, 12.0, 1053.0])            # affine(ugi(p))
    np.testing.assert_allclose(pts[1], [10.0, 10.0, 830.0])             # affine(p)
    assert info["kept_mm"] == pytest.approx(240.0)
    pts2, ok2, _ = mod.crop_points(a, "p1", 0, 1, aff, tf, bl)          # second call: cached, no registration
    assert len(calls) == 1 and np.allclose(pts2, pts) and ok2.tolist() == ok.tolist()


def test_script_main_writes_centres_and_info(monkeypatch, tmp_path):
    mod = load_script(monkeypatch)
    raw, t1 = tmp_path / "raw", tmp_path / "team1"
    (raw / "inputsTr").mkdir(parents=True)
    (t1 / "aff").mkdir(parents=True)
    sitk.WriteImage(ramp((8, 8, 100), (4.0, 4.0, 5.0), (0.0, 0.0, 0.0)), str(raw / "inputsTr" / "p1_BL_img_00.nii.gz"))
    sitk.WriteImage(ramp((8, 8, 40), (4.0, 4.0, 5.0), (0.0, 0.0, 1000.0)), str(raw / "inputsTr" / "p1_FU_img_01.nii.gz"))
    sitk.WriteTransform(sitk.TranslationTransform(3, (0.0, 0.0, 800.0)), str(t1 / "aff" / "p1_00_01_affine.h5"))
    pd.DataFrame(dict(patient=["p1", "p1", "p2"], lesion=[1, 2, 1], img_id_bl=[0, 0, 0], img_id_fu=[1, 1, 1],
                      bl_x=[10.0, 10.0, 0.0], bl_y=[10.0, 10.0, 0.0], bl_z=[250.0, 30.0, 0.0])
                 ).to_csv(t1 / "lesions.csv", index=False)

    def fake_register(fixed, moving, tf, io):
        Path(tf).write_text("x")
        return True

    monkeypatch.setattr(mod, "register", fake_register)
    monkeypatch.setattr(mod, "read", lambda tf: [Shift([0.0, 0.0, 0.0])] if Path(tf).exists() else None)
    monkeypatch.setattr(sys, "argv", ["x", str(raw), str(t1), "--io-iterations", "50", "--prealign", str(t1 / "aff")])
    mod.main()
    c = pd.read_csv(t1 / "centres" / "ugi_crop_io50.csv")
    assert c["patient"].tolist() == ["p1", "p1"]                       # p2 has no affine: left out, counted failed
    np.testing.assert_allclose(c["z_mm"], [1050.0, 830.0])
    info = pd.read_csv(t1 / "ugi_crop_io50_info.csv")
    assert info["in_crop"].tolist() == [True, False]
