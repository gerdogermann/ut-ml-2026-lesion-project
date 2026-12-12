"""Option 1 of reports/Window placement alternatives.md: how good could a choice among the existing Team 1 centres
files be, and what do the uniGradICON failures have in common? Reads files only: no registration, no GPU.

Usage: PYTHONPATH=src python scripts/team1_oracle.py TEAM1_DIR [--raw RAW] [--joint predictions.csv] [--out DIR]
           [--splits train,val] [--candidates local,ugi_io50,...] [--tau 25]

Candidates: every TEAM1_DIR/centres/*.csv except bl, propagated (the reference, not an allowed input) and the
hybrid itself, which is the baseline. Of several organ_affine_* settings, only the one with the best train median is
kept (the same rule Team 1 used to pick it). A lesion missing from a file has no candidate from that method.

Prints, per split, markdown tables binned by the hybrid's own start error (the bins of the joint runs):
  A  hybrid vs oracle (best candidate, uses the truth: a ceiling, not a method) and the label-free combinations
     coordinate median, geometric median and medoid; plus how many methods land within 10 / 20 mm of the truth
  B  which method is closest, on lesions the hybrid starts >= 20 mm off
  C  (with --raw) ugi_io50 failures (> tau mm) against the rest: scan z lengths, shared z range, lesion to scan edge
  D  (with --joint) the joint hybrid_tta error by the same bins, and by whether the oracle is within 10 mm
Writes DIR/oracle_lesions.csv (one row per lesion, every number above) for a per-lesion review.
Test split only with --splits test, and only after the configuration is frozen.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lesionloc.alignment import gated_centres
from lesionloc.candidates import (bounds_mm, coord_median, edge_distance, geometric_median, medoid, support,
                                  z_overlap)
from lesionloc.team1 import XYZ, cols, header, read_centres, read_lesions, scan_path

BINS = (0, 10, 20, 30, 40, np.inf)
SKIP = {"bl", "propagated", "hybrid_ugi_local"}


def load(lesions, path):
    """(N, 3) centres in lesion-table order, NaN where the file has no row for a lesion."""
    c = read_centres(path).drop_duplicates(["patient", "lesion"])
    return lesions[["patient", "lesion"]].merge(c, on=["patient", "lesion"], how="left")[XYZ].to_numpy(float)


def err(pred, true):
    return np.linalg.norm(pred - true, axis=1)


def pick_candidates(centres_dir, lesions, true, names=None):
    files = {p.stem: p for p in sorted(Path(centres_dir).glob("*.csv"))}
    if names:
        missing = [n for n in names if n not in files]
        assert not missing, f"no centres file for {missing}"
        return {n: load(lesions, files[n]) for n in names}
    out = {n: load(lesions, p) for n, p in files.items() if n not in SKIP and not n.startswith("organ_affine")}
    organ = {n: load(lesions, p) for n, p in files.items() if n.startswith("organ_affine")}
    if organ:
        train = (lesions["split"] == "train").to_numpy()
        best = min(organ, key=lambda n: np.nanmedian(err(organ[n][train], true[train])))
        out[best] = organ[best]
        print(f"organ_affine: kept {best} of {len(organ)} settings (best train median)")
    return out


def scan_geometry(raw, lesions, shift_z):
    """Per lesion: BL and FU z lengths, shared z length and fraction after moving BL by shift_z (a label-free
    estimate of the BL -> FU offset), and the distances of the BL lesion and of the true FU centre to their
    scan's edge. Reads image headers only."""
    cache, rows = {}, []
    for i, r in enumerate(lesions.itertuples()):
        b = []
        for tag, idx in (("BL", r.img_id_bl), ("FU", r.img_id_fu)):
            key = (r.patient, tag, int(idx))
            if key not in cache:
                cache[key] = bounds_mm(header(scan_path(raw, r.patient, tag, idx)))
            b.append(cache[key])
        shared, frac = z_overlap(b[0], b[1], shift_z[i]) if np.isfinite(shift_z[i]) else (np.nan, np.nan)
        rows.append(dict(bl_z_len=b[0][1, 2] - b[0][0, 2], fu_z_len=b[1][1, 2] - b[1][0, 2], z_shared=shared,
                         z_shared_frac=frac,
                         bl_edge=edge_distance(lesions.loc[r.Index, cols("bl")].to_numpy(float), b[0]),
                         fu_edge=edge_distance(lesions.loc[r.Index, cols("fu")].to_numpy(float), b[1])))
    g = pd.DataFrame(rows, index=lesions.index)
    g["z_len_ratio"] = g[["bl_z_len", "fu_z_len"]].max(axis=1) / g[["bl_z_len", "fu_z_len"]].min(axis=1)
    return g


def fmt(v, pct=False):
    if pd.isna(v):
        return "–"
    return f"{100 * v:.1f}%" if pct else f"{v:.2f}"


def table_a(df):
    print("| Start bin | n | Hybrid | Oracle | Coord median | Geo median | Medoid | Oracle ≤ 10 | Oracle ≤ 20 "
          "| Methods ≤ 10 (mean) | Methods ≤ 20 (mean) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for b, g in list(df.groupby("start_bin", observed=False)) + [("all", df)]:
        if not len(g):
            continue
        print(f"| {b} | {len(g)} | {fmt(g.err_hybrid.mean())} | {fmt(g.err_oracle.mean())} "
              f"| {fmt(g.err_coord_median.mean())} | {fmt(g.err_geo_median.mean())} | {fmt(g.err_medoid.mean())} "
              f"| {fmt((g.err_oracle <= 10).mean(), True)} | {fmt((g.err_oracle <= 20).mean(), True)} "
              f"| {g.n_within_10.mean():.1f} | {g.n_within_20.mean():.1f} |")


def table_b(df, names):
    far = df[df.err_hybrid >= 20]
    print(f"Lesions with hybrid start >= 20 mm: {len(far)}")
    if not len(far):
        return
    print("| Method | Closest (count) | Mean error (mm) | Median error (mm) | ≤ 20 mm |")
    print("|---|---|---|---|---|")
    counts = far.best_method.value_counts()
    for n in names:
        e = far[f"err_{n}"]
        print(f"| {n} | {int(counts.get(n, 0))} | {fmt(e.mean())} | {fmt(e.median())} | {fmt((e <= 20).mean(), True)} |")


def table_c(df, tau):
    if "err_ugi_io50" not in df or "z_shared_frac" not in df:
        print("(needs --raw and a ugi_io50 candidate)")
        return
    fail, ok = df.err_ugi_io50 > tau, df.err_ugi_io50 <= tau  # a missing ugi_io50 centre is in neither
    print(f"ugi_io50 failures (> {tau:g} mm): {int(fail.sum())} of {int(df.err_ugi_io50.notna().sum())}")
    feats = ["bl_z_len", "fu_z_len", "z_len_ratio", "z_shared", "z_shared_frac", "bl_edge", "fu_edge"]
    print("| Median of | ugi_io50 failed | ugi_io50 ok |")
    print("|---|---|---|")
    for f in feats:
        print(f"| {f} | {fmt(df.loc[fail, f].median())} | {fmt(df.loc[ok, f].median())} |")
    print("\n| Group | n | ugi_io50 failure rate |")
    print("|---|---|---|")
    groups = [("z_shared_frac < 0.9", df.z_shared_frac < 0.9), ("z_shared_frac >= 0.9", df.z_shared_frac >= 0.9),
              ("z_len_ratio > 1.5", df.z_len_ratio > 1.5), ("z_len_ratio <= 1.5", df.z_len_ratio <= 1.5),
              ("fu_edge < 30 mm", df.fu_edge < 30), ("fu_edge >= 30 mm", df.fu_edge >= 30)]
    groups += [(f"type {t}", df.lesion_type == t) for t in sorted(df.lesion_type.dropna().unique())]
    for name, k in groups:
        k = k & df.err_ugi_io50.notna()
        if k.sum():
            print(f"| {name} | {int(k.sum())} | {fmt(fail[k].mean(), True)} |")
    print("\n| Patient | n | ugi_io50 failures |")
    print("|---|---|---|")
    per = df.assign(fail=fail).groupby("patient").agg(n=("fail", "size"), fails=("fail", "sum"))
    for pid, r in per[per.fails > 0].sort_values("fails", ascending=False).head(10).iterrows():
        print(f"| {pid} | {int(r.n)} | {int(r.fails)} |")


def table_d(df):
    if "err_joint" not in df or df.err_joint.isna().all():
        print("(needs --joint with hybrid_tta rows for this split)")
        return
    print("| Start bin | n | Joint hybrid_tta | Joint, oracle ≤ 10 mm | Joint, oracle > 10 mm | Share of joint error |")
    print("|---|---|---|---|---|---|")
    total = df.err_joint.sum()
    for b, g in df.groupby("start_bin", observed=False):
        if not len(g):
            continue
        near = g.err_oracle <= 10
        print(f"| {b} | {len(g)} | {fmt(g.err_joint.mean())} | {fmt(g.err_joint[near].mean())} "
              f"| {fmt(g.err_joint[~near].mean())} | {fmt(g.err_joint.sum() / total, True)} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("team1", help="TEAM1_DIR with lesions.csv and centres/")
    ap.add_argument("--raw", help="raw data dir (inputsTr/, targetsTr/): adds the scan-geometry table C")
    ap.add_argument("--joint", help="a joint predictions.csv: adds table D (method hybrid_tta)")
    ap.add_argument("--out", default="team1_oracle", help="where oracle_lesions.csv goes")
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--candidates", default="", help="comma-separated centres file stems; default: all usable")
    ap.add_argument("--tau", type=float, default=25.0, help="hybrid gate and ugi_io50 failure threshold (mm)")
    a = ap.parse_args()
    t1 = Path(a.team1)

    les = read_lesions(t1 / "lesions.csv")
    splits = a.splits.split(",")
    # organ_affine is chosen on train whatever --splits says, so load every split, then keep the requested rows
    les = les[les["split"].isin(set(splits) | {"train"})].reset_index(drop=True)
    cands = pick_candidates(t1 / "centres", les, les[cols("fu")].to_numpy(float),
                            [n for n in a.candidates.split(",") if n])
    keep = les["split"].isin(splits).to_numpy()
    les = les[keep].reset_index(drop=True)
    cands = {n: c[keep] for n, c in cands.items()}
    true = les[cols("fu")].to_numpy(float)
    names = list(cands)
    print("candidates:", ", ".join(names))
    pts = np.stack([cands[n] for n in names], axis=1)  # (N, K, 3)

    hyb_file = t1 / "centres" / "hybrid_ugi_local.csv"
    if hyb_file.exists():
        hybrid = load(les, hyb_file)
    else:  # rebuild it with the same rule as team1_combine.py
        hybrid, _ = gated_centres(cands["local"], cands["ugi_io50"], a.tau)
    assert np.isfinite(hybrid).all(), "the hybrid must cover every lesion"

    df = les[["patient", "lesion", "split", "lesion_type", "volume_bl"]].copy()
    errs = np.linalg.norm(pts - true[:, None], axis=2)  # (N, K), NaN for a missing candidate
    for k, n in enumerate(names):
        df[f"err_{n}"] = errs[:, k]
    df["err_hybrid"] = err(hybrid, true)
    has = np.isfinite(errs).any(1)
    best = np.where(has, np.nanargmin(np.where(np.isfinite(errs), errs, np.inf), axis=1), -1)
    df["best_method"] = [names[b] if b >= 0 else "" for b in best]
    df["err_oracle"] = np.where(has, np.nanmin(np.where(np.isfinite(errs), errs, np.inf), axis=1), np.nan)
    df["err_coord_median"] = err(coord_median(pts), true)
    gm = geometric_median(pts)
    df["err_geo_median"] = err(gm, true)
    mi = medoid(pts)
    md = np.where(mi[:, None] >= 0, pts[np.arange(len(pts)), np.maximum(mi, 0)], np.nan)
    df["err_medoid"] = err(md, true)
    df["medoid_method"] = [names[i] if i >= 0 else "" for i in mi]
    df["medoid_support_15"] = support(pts, md, 15.0)  # label-free: how many methods agree with the medoid
    df["n_within_10"] = (errs <= 10).sum(1)
    df["n_within_20"] = (errs <= 20).sum(1)
    df["start_bin"] = pd.cut(df.err_hybrid, BINS, right=False)

    if a.raw:
        # BL -> FU z offset from a whole-scan method: affine, else local where affine has no row
        shift_z = np.full(len(les), np.nan)
        for n in ("local", "affine"):
            if n in cands:
                z = cands[n][:, 2] - les["bl_z"].to_numpy(float)
                shift_z = np.where(np.isfinite(z), z, shift_z)
        df = pd.concat([df, scan_geometry(a.raw, les, shift_z)], axis=1)
    if a.joint:
        j = pd.read_csv(a.joint, dtype={"patient": str})
        j = j[j.method == "hybrid_tta"][["patient", "lesion", "error_mm"]].rename(columns={"error_mm": "err_joint"})
        df = df.merge(j, on=["patient", "lesion"], how="left")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "oracle_lesions.csv", index=False, float_format="%.3f")

    for s in splits:
        d = df[df.split == s]
        if not len(d):
            continue
        print(f"\n## {s} ({len(d)} lesions, {d.patient.nunique()} patients)\n")
        print("### A. Hybrid vs oracle and label-free combinations, mean error (mm) by hybrid start error\n")
        table_a(d)
        print("\n### B. Closest method when the hybrid starts >= 20 mm off\n")
        table_b(d, names)
        print("\n### C. What the ugi_io50 failures have in common\n")
        table_c(d, a.tau)
        print("\n### D. Joint error (hybrid_tta) by start bin and oracle\n")
        table_d(d)
    print(f"\nWrote {out / 'oracle_lesions.csv'}")


if __name__ == "__main__":
    main()
