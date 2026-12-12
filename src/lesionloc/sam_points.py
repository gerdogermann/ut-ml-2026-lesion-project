"""Point bookkeeping for the SAM / UAE anatomical-embedding match (scripts/team1_sam.py). No torch, no network.

The official SAM code (tools/utils.read_image) turns every scan into an "LPS+" voxel grid: torchio ToCanonical
(axes reordered and flipped to RAS), then a flip of the first two axes (to LPS). Its points are voxel indices
(x, y, z) in that grid, at the scan's own resolution, with x along patient left, y along posterior, z along superior.
These helpers map patient mm (SimpleITK physical points, as in the lesion table) to that grid and back, from the image
header alone. team1_sam.py --check compares them with read_image on real scans.
Imports only numpy: the SAM venv runs Python 3.9 (for torch 1.9 / mmcv-full 1.4.7), where lesionloc.team1 does not
import (lesionloc.alignment uses `str | Path`).
"""
import numpy as np


def index_to_mm(h, voxel_xyz):
    """Same as lesionloc.team1.index_to_mm: continuous voxel index -> patient mm, from a header (or image)."""
    d = np.array(h.GetDirection()).reshape(3, 3)
    return np.array(h.GetOrigin()) + d @ (np.array(h.GetSpacing()) * np.asarray(voxel_xyz, dtype=float))


def lps_axes(direction):
    """For each LPS axis a: perm[a], the voxel axis that runs along it, and flip[a], True if it runs the other way.

    direction: the SimpleITK direction matrix (flat or 3x3; column j = voxel axis j in LPS mm). Like nibabel
    io_orientation, each voxel axis goes to the patient axis it is closest to (greedy on the largest |cosine|).
    """
    d = np.asarray(direction, dtype=float).reshape(3, 3)
    perm, flip = np.full(3, -1), np.zeros(3, bool)
    axes, vox = {0, 1, 2}, {0, 1, 2}
    while axes:
        a, j = max(((a, j) for a in axes for j in vox), key=lambda t: abs(d[t]))
        perm[a], flip[a] = j, d[a, j] < 0
        axes.discard(a)
        vox.discard(j)
    return perm, flip


def to_lps_index(index, size, direction):
    """Voxel index (i, j, k) of the file (SimpleITK order) -> (x, y, z) index in the LPS+ grid. Continuous is fine."""
    perm, flip = lps_axes(direction)
    i, n = np.asarray(index, dtype=float), np.asarray(size, dtype=float)
    return np.where(flip, n[perm] - 1 - i[perm], i[perm])


def from_lps_index(lps, size, direction):
    """Inverse of to_lps_index."""
    perm, flip = lps_axes(direction)
    lps, n = np.asarray(lps, dtype=float), np.asarray(size, dtype=float)
    out = np.empty(3)
    out[perm] = np.where(flip, n[perm] - 1 - lps, lps)
    return out


def mm_to_lps_index(h, mm):
    """Patient mm (SimpleITK physical point) -> continuous (x, y, z) index in the LPS+ grid of image / header h."""
    d = np.array(h.GetDirection()).reshape(3, 3)
    index = np.linalg.solve(d @ np.diag(h.GetSpacing()), np.asarray(mm, dtype=float) - np.array(h.GetOrigin()))
    return to_lps_index(index, h.GetSize(), h.GetDirection())


def lps_index_to_mm(h, lps):
    """(x, y, z) index in the LPS+ grid -> patient mm."""
    return index_to_mm(h, from_lps_index(lps, h.GetSize(), h.GetDirection()))


def clip_index(lps, size):
    """Round an LPS+ index to the nearest voxel inside a grid of the given (LPS-ordered) size."""
    return np.clip(np.round(np.asarray(lps, dtype=float)), 0, np.asarray(size) - 1).astype(int)


def grid_size_lps(h):
    """Size of the LPS+ grid of image / header h, in (x, y, z) order."""
    perm, _ = lps_axes(h.GetDirection())
    return np.asarray(h.GetSize())[perm]


def shard_patients(patients, shard):
    """'K/N' -> every N-th patient from K (sorted, unique); '' -> all. Patients, not pairs, so that a patient's
    scans are read and embedded by one job only."""
    p = sorted(set(patients))
    if not shard:
        return p
    k, n = map(int, shard.split("/"))
    assert 0 <= k < n, shard
    return p[k::n]


def nms_peaks(zyx, values, spacing_zyx, k=5, radius_mm=20.0):
    """Greedy non-max suppression of candidate peaks on a voxel grid.

    zyx: (N, 3) voxel indices, values: (N,) scores, spacing_zyx: voxel size in mm per axis. Takes the highest score,
    then the next one that is more than radius_mm from every peak already taken, up to k peaks. Returns the chosen
    row numbers in rank order (fewer than k when the candidates run out).
    """
    zyx, values = np.asarray(zyx, dtype=float), np.asarray(values, dtype=float)
    mm = zyx * np.asarray(spacing_zyx, dtype=float)
    chosen = []
    for i in np.argsort(-values, kind="stable"):
        if len(chosen) == k:
            break
        if all(np.linalg.norm(mm[i] - mm[j]) > radius_mm for j in chosen):
            chosen.append(i)
    return chosen


def pad_ranks(points, k):
    """Repeat the rank-1 entry until there are k entries (a lesion with fewer than k separate peaks)."""
    points = list(points)
    assert points, "need at least one peak"
    return points + [points[0]] * (k - len(points))
