"""Option 3c of reports/Window placement alternatives.md: run Team 2 at several Team 1 windows, keep one answer.

Input: per lesion, K Team 2 predictions (one per window) with a badness score, lower = better: the TTA spread (RMS
distance of the flip predictions from their mean, mm), or minus a confidence such as the map `peak` or `mass`
(model.map_confidence). NaN (Team 2 fell back to the window centre) counts as worst. The rules use no labels:
  min_spread  the prediction whose TTA predictions agree best
  agree       if two or more predictions lie within `radius` mm of each other, the mean of the largest such group
              (ties: the group around the lower-spread prediction); otherwise min_spread
  medoid      the prediction with the smallest summed distance to the others (ties: lower spread)
"""
import numpy as np


def _spread(s):
    s = np.asarray(s, float)
    return np.where(np.isfinite(s), s, np.inf)


def min_spread(points, spreads):
    """points (N, K, 3), spreads (N, K) -> (N, 3) and the chosen index (N,)."""
    k = np.argmin(_spread(spreads), axis=1)
    return points[np.arange(len(points)), k], k


def agree(points, spreads, radius=5.0):
    """Mean of the largest group of predictions within `radius` mm of one member; min_spread if no two agree.
    Returns (N, 3) points and, per lesion, the size of the group used (1 = no agreement)."""
    points, s = np.asarray(points, float), _spread(spreads)
    d = np.linalg.norm(points[:, :, None] - points[:, None, :], axis=-1)  # (N, K, K)
    near = d <= radius
    support = near.sum(axis=2)  # members within radius of each candidate, itself included
    out, size = np.empty((len(points), 3)), np.empty(len(points), int)
    fallback, _ = min_spread(points, spreads)
    for i in range(len(points)):
        best = max(range(points.shape[1]), key=lambda k: (support[i, k], -s[i, k]))  # most support, then spread
        size[i] = support[i, best]
        out[i] = points[i, near[i, best]].mean(axis=0) if size[i] >= 2 else fallback[i]
    return out, size


def medoid(points, spreads):
    """The prediction with the smallest summed distance to the others; ties go to the lower spread."""
    points, s = np.asarray(points, float), _spread(spreads)
    total = np.linalg.norm(points[:, :, None] - points[:, None, :], axis=-1).sum(axis=2)
    k = np.array([min(range(points.shape[1]), key=lambda j: (round(total[i, j], 6), s[i, j]))
                  for i in range(len(points))])
    return points[np.arange(len(points)), k], k
