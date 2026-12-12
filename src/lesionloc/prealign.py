"""Option 2 of reports/Window placement alternatives.md: give uniGradICON a pre-aligned, cropped scan pair.

uniGradICON resamples each input to a fixed grid. With raw BL and FU scans that cover different body ranges (whole
body against chest), the network sees coarse voxels and must find a large z shift; the oracle check found that most
of its failures are such pairs. Here the FU scan is first moved onto the BL grid with Team 1's affine transform
(BL point -> FU point), which also cuts FU to the BL extent; then both are cropped to the BL slices that FU covers,
plus a margin. uniGradICON then registers fixed = BL crop, moving = FU-on-BL crop, and a BL point p maps to
FU as affine(ugi(p)).
"""
import numpy as np
import SimpleITK as sitk

PAD = -5000.0  # below any CT value: marks BL voxels the FU scan does not cover; replaced by AIR afterwards
AIR = -1000.0


def z_axis(img):
    """Index axis (0, 1, 2 = i, j, k) whose direction is closest to patient z."""
    d = np.array(img.GetDirection()).reshape(3, 3)
    return int(np.argmax(np.abs(d[2])))


def _crop(img, axis, lo, hi):
    idx, size = [0, 0, 0], list(img.GetSize())
    idx[axis], size[axis] = lo, hi - lo + 1
    return sitk.RegionOfInterest(img, size, idx)


def prealign_crop(fixed, moving, affine, margin_mm=20.0, min_cover=0.5):
    """Resample `moving` onto the `fixed` grid through `affine` (fixed point -> moving point), then crop both along
    the fixed z axis to the slices FU covers, widened by `margin_mm` on each side (inside the fixed scan).

    A slice counts as covered when at least `min_cover` of the best-covered slice's voxels come from FU, so a
    slanted edge or a narrower FU field of view does not cut the range. Returns (fixed_crop, moving_crop, info),
    both crops Int16 on the same grid, or (None, None, info) when FU covers no slice (affine far off).
    info: axis, lo, hi (slice range kept), n_slices (of fixed), covered_mm, kept_mm.
    """
    moved = sitk.Resample(sitk.Cast(moving, sitk.sitkFloat32), fixed, affine, sitk.sitkLinear, PAD,
                          sitk.sitkFloat32)
    arr = sitk.GetArrayFromImage(moved)  # numpy order (k, j, i): index axis a is numpy axis 2 - a
    axis = z_axis(fixed)
    npax = 2 - axis
    cover = (arr > PAD / 2).mean(axis=tuple(a for a in range(3) if a != npax))
    n, sp = fixed.GetSize()[axis], fixed.GetSpacing()[axis]
    info = dict(axis=axis, lo=-1, hi=-1, n_slices=n, covered_mm=0.0, kept_mm=0.0)
    if cover.max() <= 0:
        return None, None, info
    rows = np.flatnonzero(cover >= min_cover * cover.max())
    m = int(np.ceil(margin_mm / sp))
    lo, hi = max(0, int(rows.min()) - m), min(n - 1, int(rows.max()) + m)
    info.update(lo=lo, hi=hi, covered_mm=float((rows.max() - rows.min() + 1) * sp), kept_mm=float((hi - lo + 1) * sp))
    arr[arr <= PAD / 2] = AIR
    out = sitk.GetImageFromArray(np.clip(arr, -32768, 32767).astype(np.int16))
    out.CopyInformation(fixed)
    return _crop(sitk.Cast(fixed, sitk.sitkInt16), axis, lo, hi), _crop(out, axis, lo, hi), info


def grid_of(img):
    """The geometry of an image as plain lists (JSON-friendly), enough for inside()."""
    return dict(origin=list(img.GetOrigin()), spacing=list(img.GetSpacing()),
                direction=list(img.GetDirection()), size=list(img.GetSize()))


def inside(grid, pts_mm):
    """True for each point (mm) that lies inside the voxel grid `grid` (from grid_of), half a voxel included."""
    o, s = np.array(grid["origin"]), np.array(grid["spacing"])
    d = np.array(grid["direction"]).reshape(3, 3)
    idx = (np.linalg.solve(d, (np.asarray(pts_mm, float) - o).T).T) / s
    return np.all((idx >= -0.5) & (idx <= np.array(grid["size"]) - 0.5), axis=1)
