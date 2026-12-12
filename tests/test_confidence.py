"""Label-free Team 2 confidence (model.map_confidence) and its path into PatchPredictor and the joint CSV."""
import numpy as np
import torch

from lesionloc.model import GRID, SiameseNet, cell_mm, map_confidence
from lesionloc.prediction import PatchPredictor


def test_sharp_single_peak_beats_flat_and_split_maps():
    coords = cell_mm()
    sharp = torch.full((1, GRID, GRID, GRID), -10.0)
    sharp[0, 16, 16, 16] = 10.0
    flat = torch.zeros((1, GRID, GRID, GRID))
    split = torch.full((1, GRID, GRID, GRID), -10.0)
    split[0, 4, 4, 4] = split[0, 28, 28, 28] = 10.0       # two equal peaks far apart
    peak, mass = map_confidence(torch.cat([sharp, flat, split]), coords)
    assert peak[0] > 0.99 and mass[0] > 0.99
    assert peak[1] < 1e-4 and mass[1] < 0.01               # flat: 1/32^3 per cell
    assert abs(peak[2] - 0.5) < 0.01 and abs(mass[2] - 0.5) < 0.01


def test_mass_counts_cells_within_radius_per_axis():
    coords = cell_mm()                                     # cells 4 mm apart
    lg = torch.full((1, GRID, GRID, GRID), -30.0)
    lg[0, 10, 10, 10] = 0.0
    lg[0, 10, 10, 12] = 0.0                                # 8 mm away in x: inside r = 8
    lg[0, 10, 10, 13] = 0.0                                # 12 mm away: outside
    peak, mass = map_confidence(lg, coords, r_mm=8.0)
    assert abs(mass.item() - 2 / 3) < 1e-3 and abs(peak.item() - 1 / 3) < 1e-3


def test_predictor_returns_scalar_confidences(tmp_path):
    torch.manual_seed(0)
    ckpt = tmp_path / "m.pt"
    torch.save(SiameseNet(bl_mask=True, k=5).state_dict(), ckpt)
    pred = PatchPredictor(ckpt, tta=True)
    rng = np.random.default_rng(0)
    out = pred.predict(rng.normal(size=(64,) * 3), rng.normal(size=(64,) * 3), np.zeros((64,) * 3))
    assert {"plain", "tta", "spread", "peak", "mass"} <= set(out)
    assert 0 < out["peak"] <= out["mass"] <= 1
