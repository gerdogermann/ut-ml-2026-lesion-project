import itertools

import numpy as np
import pytest
import SimpleITK as sitk

from lesionloc.sam_points import (clip_index, from_lps_index, grid_size_lps, lps_axes, lps_index_to_mm,
                                  mm_to_lps_index, shard_patients, to_lps_index)


def oriented(perm, flip, lps_size=(7, 9, 5), spacing_lps=(0.8, 0.9, 2.5)):
    """A random LPS+ volume A[x, y, z] and the same volume stored with voxel axis perm[a] along LPS axis a,
    reversed where flip[a]. Returns (A, image)."""
    rng = np.random.default_rng(0)
    a = rng.integers(0, 1000, lps_size).astype(np.int16)
    s = a[tuple(slice(None, None, -1) if f else slice(None) for f in flip)]  # still indexed [x, y, z]
    inv = np.argsort(perm)
    v = np.transpose(s, inv)  # v[i0, i1, i2] with voxel axis perm[a] = LPS axis a
    img = sitk.GetImageFromArray(np.transpose(v, (2, 1, 0)))  # sitk arrays are [k, j, i]
    d = np.zeros((3, 3))
    for ax in range(3):
        d[ax, perm[ax]] = -1.0 if flip[ax] else 1.0
    img.SetDirection(d.flatten().tolist())
    img.SetSpacing([spacing_lps[np.where(perm == j)[0][0]] for j in range(3)])
    img.SetOrigin([12.0, -30.0, 400.0])
    return a, img


CASES = [(np.array(p), np.array(f)) for p in itertools.permutations(range(3))
         for f in itertools.product([False, True], repeat=3)]


@pytest.mark.parametrize("perm,flip", CASES[::5] + [CASES[0], CASES[-1]])
def test_lps_index_finds_the_same_voxel(perm, flip):
    a, img = oriented(perm, flip)
    p, f = lps_axes(img.GetDirection())
    assert (p == perm).all() and (f == flip).all()
    arr = sitk.GetArrayFromImage(img)
    assert (grid_size_lps(img) == a.shape).all()
    for idx in itertools.product(*(range(n) for n in img.GetSize())):
        x, y, z = to_lps_index(idx, img.GetSize(), img.GetDirection()).astype(int)
        assert arr[idx[2], idx[1], idx[0]] == a[x, y, z]
        assert np.allclose(from_lps_index((x, y, z), img.GetSize(), img.GetDirection()), idx)


@pytest.mark.parametrize("perm,flip", [(np.array([0, 1, 2]), np.array([False, False, False])),
                                       (np.array([1, 0, 2]), np.array([True, False, True])),
                                       (np.array([2, 0, 1]), np.array([False, True, False]))])
def test_mm_round_trip_and_lps_steps(perm, flip):
    _, img = oriented(perm, flip)
    mm = np.array([15.3, -25.1, 405.7])
    lps = mm_to_lps_index(img, mm)
    assert np.allclose(lps_index_to_mm(img, lps), mm)
    # one step along LPS x moves the point towards patient left (+x in mm) by the x spacing
    step = lps_index_to_mm(img, lps + [1, 0, 0]) - mm
    assert np.allclose(step, [0.8, 0, 0])
    step = lps_index_to_mm(img, lps + [0, 0, 1]) - mm
    assert np.allclose(step, [0, 0, 2.5])


def test_matches_sitk_physical_point():
    _, img = oriented(np.array([0, 1, 2]), np.array([True, True, False]))  # the usual RAS-stored NIfTI
    idx = (2, 3, 4)
    mm = img.TransformIndexToPhysicalPoint(idx)
    lps = mm_to_lps_index(img, mm)
    assert np.allclose(lps, [7 - 1 - 2, 9 - 1 - 3, 4])


def test_slightly_oblique_direction_picks_nearest_axis():
    t = 0.1
    d = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    p, f = lps_axes(d.flatten())
    assert (p == [0, 1, 2]).all() and not f.any()


def test_clip_index():
    assert (clip_index([-0.4, 8.6, 2.5], (7, 9, 5)) == [0, 8, 2]).all()


def test_shard_patients():
    ps = ["b", "a", "c", "a", "d"]
    assert shard_patients(ps, "") == ["a", "b", "c", "d"]
    assert shard_patients(ps, "1/2") == ["b", "d"]
    parts = [shard_patients(ps, f"{k}/3") for k in range(3)]
    assert sorted(sum(parts, [])) == ["a", "b", "c", "d"]


def test_index_to_mm_same_as_team1():
    from lesionloc import sam_points, team1
    _, img = oriented(np.array([1, 0, 2]), np.array([True, False, True]))
    v = [1.5, 2.25, 3.0]
    assert np.allclose(sam_points.index_to_mm(img, v), team1.index_to_mm(img, v))


def test_nms_peaks_keeps_separate_peaks_in_rank_order():
    from lesionloc.sam_points import nms_peaks, pad_ranks
    zyx = [[0, 0, 0], [0, 0, 5], [0, 0, 30], [0, 0, 31], [10, 0, 0]]
    vals = [0.9, 0.8, 0.85, 0.7, 0.6]
    # x spacing 1 mm, z spacing 3 mm: rows 1 (5 mm) and 3 (1 mm from row 2) are suppressed, row 4 is 30 mm away
    assert nms_peaks(zyx, vals, (3.0, 1.0, 1.0), k=5, radius_mm=20) == [0, 2, 4]
    assert nms_peaks(zyx, vals, (3.0, 1.0, 1.0), k=2, radius_mm=20) == [0, 2]
    # exactly 20 mm is not "more than 20 mm"
    assert nms_peaks([[0, 0, 0], [0, 0, 20]], [1.0, 0.5], (1, 1, 1), radius_mm=20) == [0]
    assert pad_ranks(["a", "b"], 4) == ["a", "b", "a", "a"]
