"""Several FU window-centre candidates per lesion: label-free combinations and scan-geometry features.

Used by scripts/team1_oracle.py to measure how much better than the hybrid gate a selection over the existing
Team 1 centres files could be. Nothing here reads FU labels: the combinations and features can also serve a
selector at inference. Candidate arrays are (N, K, 3) in patient mm; a NaN row is a missing candidate.
"""
import numpy as np


def _valid(points):
    points = np.asarray(points, float)
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError(f"Expected (N, K, 3) candidates, got {points.shape}")
    return points, np.isfinite(points).all(axis=2)


def coord_median(points):
    """Per-axis median over the valid candidates of each lesion. NaN when a lesion has none."""
    points, ok = _valid(points)
    out = np.full((len(points), 3), np.nan)
    for i in range(len(points)):
        if ok[i].any():
            out[i] = np.median(points[i, ok[i]], axis=0)
    return out


def geometric_median(points, iters=200, eps=1e-6):
    """Weiszfeld's point minimising the summed Euclidean distance to the valid candidates of each lesion.
    Unlike the mean, it stays with the majority when one candidate is far off."""
    points, ok = _valid(points)
    out = np.full((len(points), 3), np.nan)
    for i in range(len(points)):
        p = points[i, ok[i]]
        if not len(p):
            continue
        y = np.median(p, axis=0)
        for _ in range(iters):
            d = np.linalg.norm(p - y, axis=1)
            if (d < eps).any():  # y sits on a candidate: Weiszfeld's step is undefined there, and it is optimal
                break            # often enough (an exact majority point) to stop
            w = 1.0 / d
            nxt = (w[:, None] * p).sum(0) / w.sum()
            if np.linalg.norm(nxt - y) < eps:
                y = nxt
                break
            y = nxt
        out[i] = y
    return out


def medoid(points):
    """Index of the valid candidate with the smallest summed distance to the other valid candidates,
    per lesion; -1 when a lesion has none."""
    points, ok = _valid(points)
    idx = np.full(len(points), -1)
    for i in range(len(points)):
        j = np.nonzero(ok[i])[0]
        if not len(j):
            continue
        p = points[i, j]
        cost = np.linalg.norm(p[:, None] - p[None], axis=2).sum(1)
        idx[i] = j[int(np.argmin(cost))]
    return idx


def support(points, centre, radius_mm):
    """Number of valid candidates within radius_mm of `centre` (N, 3), per lesion: how many methods agree."""
    points, ok = _valid(points)
    d = np.linalg.norm(points - np.asarray(centre, float)[:, None], axis=2)
    return np.where(ok, d <= radius_mm, False).sum(1)


def bounds_mm(h):
    """Physical (min, max) corner of a scan as (2, 3), from a SimpleITK image or header reader.
    Uses all 8 corners of the voxel grid, so any direction matrix works."""
    size = np.array(h.GetSize(), float)
    d = np.array(h.GetDirection()).reshape(3, 3)
    sp, o = np.array(h.GetSpacing()), np.array(h.GetOrigin())
    corners = np.array([[i, j, k] for i in (-0.5, size[0] - 0.5) for j in (-0.5, size[1] - 0.5)
                        for k in (-0.5, size[2] - 0.5)])
    pts = o + (corners * sp) @ d.T
    return np.stack([pts.min(0), pts.max(0)])


def z_overlap(bl_bounds, fu_bounds, shift_z=0.0):
    """Shared z length (mm) of the BL scan, moved by shift_z, and the FU scan, and that length over the
    shorter scan's length (1 = the shorter scan lies fully inside the other one's z range)."""
    (b0, b1), (f0, f1) = bl_bounds[:, 2] + shift_z, fu_bounds[:, 2]
    shared = max(0.0, min(b1, f1) - max(b0, f0))
    return shared, shared / max(min(b1 - b0, f1 - f0), 1e-9)


def edge_distance(point, bounds):
    """Distance (mm) from a point to the nearest face of the scan's bounding box; negative when outside."""
    point = np.asarray(point, float)
    return float(np.min(np.r_[point - bounds[0], bounds[1] - point]))
