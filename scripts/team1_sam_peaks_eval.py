"""Recall@K of the top-K SAM peaks (scripts/team1_sam.py --peaks). Reads small CSV files only: run it locally.

Usage: PYTHONPATH=src python scripts/team1_sam_peaks_eval.py SAM_PEAKS_CSV LESIONS_CSV HYBRID_CENTRES_CSV
           [--splits train,val] [--far 20]
recall@K = share of lesions with at least one of ranks 1..K within 10 mm (and 20 mm) of the true FU centre. Printed
for the raw peaks and for the refined points (fp_*; the raw peak where the refinement failed), for all lesions and
for the lesions where the hybrid starts >= --far mm off. Also: how often the best of the K points is not rank 1.
"""
import argparse

import numpy as np
import pandas as pd

from lesionloc.team1 import XYZ, cols, read_centres, read_lesions

FP = ["fp_x_mm", "fp_y_mm", "fp_z_mm"]


def errors(peaks, lesions, which):
    """(N lesions, K) error matrix in mm, lesion-table order. which: 'peak' or 'refined'."""
    p = peaks.copy()
    if which == "refined":
        ok = p.reindex(columns=FP).notna().all(axis=1)
        p.loc[ok, XYZ] = p.loc[ok, FP].to_numpy()
    k = int(p["rank"].max())
    m = lesions[["patient", "lesion", *cols("fu")]].merge(p[["patient", "lesion", "rank", *XYZ]],
                                                           on=["patient", "lesion"], how="left")
    m["err"] = np.linalg.norm(m[XYZ].to_numpy(float) - m[cols("fu")].to_numpy(float), axis=1)
    e = m.pivot_table(index=["patient", "lesion"], columns="rank", values="err", aggfunc="first")
    e = lesions[["patient", "lesion"]].merge(e.reset_index(), on=["patient", "lesion"], how="left")
    return e[list(range(1, k + 1))].to_numpy(float)


def pct(x):
    return f"{100 * np.mean(x):.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("peaks")
    ap.add_argument("lesions")
    ap.add_argument("hybrid")
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--far", type=float, default=20.0)
    a = ap.parse_args()
    peaks = pd.read_csv(a.peaks, dtype={"patient": str})
    les = read_lesions(a.lesions)
    les = les[les.split.isin(a.splits.split(","))].reset_index(drop=True)
    hyb = les[["patient", "lesion"]].merge(read_centres(a.hybrid), on=["patient", "lesion"], how="left")
    start = np.linalg.norm(hyb[XYZ].to_numpy(float) - les[cols("fu")].to_numpy(float), axis=1)
    E = {w: errors(peaks, les, w) for w in ("peak", "refined")}
    K = E["peak"].shape[1]
    fpd = peaks.reindex(columns=FP).to_numpy(float) - peaks[XYZ].to_numpy(float)
    print(f"refined point to its own peak: median {np.nanmedian(np.linalg.norm(fpd, axis=1)):.1f} mm, "
          f"refinement failed on {int(np.isnan(fpd).any(1).sum())} of {len(peaks)} peaks; "
          f"lesions with fewer than {K} separate peaks: {int((peaks.groupby(['patient', 'lesion']).n_peaks.first() < K).sum())}")
    for s in a.splits.split(","):
        k = (les.split == s).to_numpy()
        for name, sub in (("all lesions", k), (f"hybrid start >= {a.far:g} mm", k & (start >= a.far))):
            print(f"\n### {s}, {name} (n = {sub.sum()})\n")
            print("| K | Peak ≤ 10 mm | Peak ≤ 20 mm | Refined ≤ 10 mm | Refined ≤ 20 mm |")
            print("|---|---|---|---|---|")
            for kk in range(1, K + 1):
                cells = [pct(np.nanmin(E[w][sub, :kk], axis=1) <= t) for w in ("peak", "refined") for t in (10, 20)]
                print(f"| {kk} | " + " | ".join(cells) + " |")
            for w in ("peak", "refined"):
                e = E[w][sub]
                best = np.nanmin(e, axis=1)
                not1 = best < e[:, 0] - 1e-6
                print(f"\n{w}: best of {K} is not rank 1 for {pct(not1)} of lesions; "
                      f"rank 1 > 10 mm but another rank ≤ 10 mm: {pct((e[:, 0] > 10) & (best <= 10))}; "
                      f"mean of best {best.mean():.2f} mm vs rank 1 {e[:, 0].mean():.2f} mm")


if __name__ == "__main__":
    main()
