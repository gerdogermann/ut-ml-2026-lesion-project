"""Option 4 numbers: is the SAM / UAE point match a candidate that fails for other reasons than registration?

Usage: PYTHONPATH=src python scripts/team1_sam_eval.py TEAM1_DIR ORACLE_BASE ORACLE_SAM [--methods sam,sam_fp]
           [--splits train,val] [--tau 25]
TEAM1_DIR: a Team 1 folder (lesions.csv, centres/*.csv) that has the SAM centres files.
ORACLE_BASE, ORACLE_SAM: oracle_lesions.csv of scripts/team1_oracle.py without and with the SAM candidates.
Prints markdown tables per split:
  1 every method: n, mean, median, CPM@10, share inside the 128 mm window (every axis within 56 mm); a lesion with
    no centre counts as a miss for CPM@10 and the window share
  2 SAM by the hybrid's start bin
  3 lesions with the hybrid >= 20 mm off: share within 10 / 20 mm
  4 oracle without and with SAM, by start bin
  5 failures (> tau mm) of SAM against failures of ugi_io50 and of the hybrid
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lesionloc.team1 import XYZ, cols, read_centres, read_lesions

BINS = (0, 10, 20, 30, 40, np.inf)
HALF = 56.0  # Team 2 keeps the lesion if every axis is within 56 mm of the 128 mm window centre


def offsets(lesions, path):
    c = read_centres(path).drop_duplicates(["patient", "lesion"])
    p = lesions[["patient", "lesion"]].merge(c, on=["patient", "lesion"], how="left")[XYZ].to_numpy(float)
    return p - lesions[cols("fu")].to_numpy(float)


def pct(k):
    return f"{100 * np.mean(k):.1f}%" if len(k) else "–"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("team1")
    ap.add_argument("oracle_base")
    ap.add_argument("oracle_sam")
    ap.add_argument("--methods", default="sam,sam_fp")
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--tau", type=float, default=25.0)
    a = ap.parse_args()
    t1 = Path(a.team1)
    sams = a.methods.split(",")
    les = read_lesions(t1 / "lesions.csv")
    les = les[les.split.isin(a.splits.split(","))].reset_index(drop=True)
    names = [n for n in ["hybrid_ugi_local", "ugi_io50", "local", "affine", *sams] if (t1 / "centres" / f"{n}.csv").exists()]
    d = {n: offsets(les, t1 / "centres" / f"{n}.csv") for n in names}
    e = pd.DataFrame({n: np.linalg.norm(v, axis=1) for n, v in d.items()})
    inwin = pd.DataFrame({n: (np.abs(v) <= HALF).all(1) for n, v in d.items()})  # NaN compares False: a miss
    e["split"] = les.split.to_numpy()
    e["start_bin"] = pd.cut(e.hybrid_ugi_local, BINS, right=False)
    key = ["patient", "lesion"]
    ob = les[key].merge(pd.read_csv(a.oracle_base, dtype={"patient": str}), on=key, how="left")
    osm = les[key].merge(pd.read_csv(a.oracle_sam, dtype={"patient": str}), on=key, how="left")
    e["oracle_base"], e["oracle_sam"] = ob.err_oracle.to_numpy(), osm.err_oracle.to_numpy()
    e["best_sam"] = osm.best_method.isin(sams).to_numpy()

    for s in a.splits.split(","):
        k = (e.split == s).to_numpy()
        g, w = e[k], inwin[k]
        print(f"\n## {s} ({k.sum()} lesions)\n")
        print("### 1. Every method\n")
        print("| Method | n with centre | Mean (mm) | Median (mm) | CPM@10 | Inside window |")
        print("|---|---|---|---|---|---|")
        for n in names:
            print(f"| {n} | {g[n].notna().sum()} | {g[n].mean():.2f} | {g[n].median():.2f} | {pct(g[n] <= 10)} "
                  f"| {pct(w[n])} |")
        print("\n### 2. By hybrid start bin (mean mm / share within 10 mm)\n")
        print("| Start bin | n | Hybrid | " + " | ".join(sams) + " |")
        print("|---|---|---|" + "---|" * len(sams))
        for b, gb in g.groupby("start_bin", observed=False):
            if len(gb):
                cells = " | ".join(f"{gb[m].mean():.2f} / {pct(gb[m] <= 10)}" for m in sams)
                print(f"| {b} | {len(gb)} | {gb.hybrid_ugi_local.mean():.2f} | {cells} |")
        far = g[g.hybrid_ugi_local >= 20]
        print(f"\n### 3. Hybrid starts >= 20 mm off ({len(far)} lesions)\n")
        print("| Method | Within 10 mm | Within 20 mm | Inside window |")
        print("|---|---|---|---|")
        for n in names:
            print(f"| {n} | {pct(far[n] <= 10)} | {pct(far[n] <= 20)} | {pct(w.loc[far.index, n])} |")
        print("\n### 4. Oracle (best candidate, uses the truth) without and with SAM\n")
        print("| Start bin | n | Oracle mean, base | Oracle mean, + SAM | Oracle <= 10, base | Oracle <= 10, + SAM "
              "| SAM is closest |")
        print("|---|---|---|---|---|---|---|")
        for b, gb in list(g.groupby("start_bin", observed=False)) + [("all", g)]:
            if len(gb):
                print(f"| {b} | {len(gb)} | {gb.oracle_base.mean():.2f} | {gb.oracle_sam.mean():.2f} "
                      f"| {pct(gb.oracle_base <= 10)} | {pct(gb.oracle_sam <= 10)} | {pct(gb.best_sam)} |")
        print(f"\n### 5. Failures (> {a.tau:g} mm): does SAM fail on the same lesions?\n")
        print("| SAM method | Reference | n | Ref fails | SAM fails | SAM fails if ref fails | SAM fails if ref ok "
              "| Both fail | Phi |")
        print("|---|---|---|---|---|---|---|---|---|")
        for m in sams:
            for ref in ("ugi_io50", "hybrid_ugi_local"):
                h = g[g[m].notna() & g[ref].notna()]
                fm, fr = (h[m] > a.tau).to_numpy(), (h[ref] > a.tau).to_numpy()
                phi = np.corrcoef(fm, fr)[0, 1] if fm.std() and fr.std() else np.nan
                print(f"| {m} | {ref} | {len(h)} | {pct(fr)} | {pct(fm)} | {pct(fm[fr])} | {pct(fm[~fr])} "
                      f"| {int((fm & fr).sum())} | {phi:.2f} |")


if __name__ == "__main__":
    main()
