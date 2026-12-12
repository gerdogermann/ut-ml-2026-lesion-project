"""Longitudinal-CT correspondence and voxel-coordinate fields."""
import re

import numpy as np

KEEP = {"UNCHANGED", "MERGING"}  # lesions that exist in both scans


def parse_xyz(v):
    """'[1.0, 2.0, 3.0]' / '(1 2 3)' -> array of 3 floats, or None if empty."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    nums = re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", str(v))
    return np.array(nums[:3], dtype=float) if len(nums) >= 3 else None
