"""Option 3c: combine joint runs that used different Team 1 windows (src/lesionloc/multiwindow.py). Reads files only.

Usage: PYTHONPATH=src python scripts/multi_window.py --run hybrid=RUN/predictions.csv --run sam_fp=... [--run ...]
           [--baseline hybrid] [--readout hybrid_tta] [--radius 5] [--out DIR] [--boot 2000]

Each --run is the predictions.csv of scripts/evaluate_joint.py with one centres file (same split, same frozen Team 2
checkpoint). From each run the --readout rows are used (default hybrid_tta: the Team 2 TTA prediction in that run's
window; the name is fixed by evaluate_joint.py whatever the centres were). For every set of two or more runs that contains the baseline (with more than 3 runs only the full set,
unless --all-subsets), prints
the mean / median / CPM@10 / CPM@20 / patient mean of: each single run, the oracle (best run per lesion, uses the
truth: a ceiling), best_spread / best_peak / best_mass (the window with the best Team 2 score; peak and mass need
runs made with them), agree (radius fixed BEFORE looking at results: --radius) and medoid (tie-break: --score); and a paired
patient-level bootstrap of the mean difference against --baseline. Then the full set by the baseline's start bin,
and agree at other radii as a sensitivity check only (choosing the radius on these numbers would tune on val).
Writes DIR/multi_window_lesions.csv.
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from lesionloc.multiwindow import agree, medoid, min_spread

P, T, C = ["pred_x", "pred_y", "pred_z"], ["true_x", "true_y", "true_z"], ["centre_x", "centre_y", "centre_z"]
BINS = [0, 10, 20, 30, 40, np.inf]


def load(runs, readout):
    """One wide table: patient, lesion, truth, and per run its prediction, window centre, spread and status."""
    merged = None
    for name, path in runs:
        p = pd.read_csv(path, dtype={"patient": str})
        p = p[p["method"] == readout]
        assert len(p) and not p.duplicated(["patient", "lesion"]).any(), f"{path}: no or duplicate {readout} rows"
        keep = p[["patient", "lesion", *T]].copy()
        for c in (*P, *C):
            keep[f"{name}:{c}"] = p[c].to_numpy()
        keep[f"{name}:spread"] = p["spread"].to_numpy()
        for c in ("peak", "mass"):  # confidence columns exist only in runs made after they were added
            keep[f"{name}:{c}"] = p[c].to_numpy() if c in p else np.nan
        keep[f"{name}:status"] = p["status"].to_numpy()
        if merged is None:
            merged = keep
            continue
        n = len(merged)
        merged = merged.merge(keep, on=["patient", "lesion"], suffixes=("", "_new"))
        assert len(merged) == n == len(keep), f"{path}: lesion set differs from the first run"
        assert np.allclose(merged[T].to_numpy(), merged[[t + "_new" for t in T]].to_numpy()), f"{path}: truth differs"
        merged = merged.drop(columns=[t + "_new" for t in T])
    return merged.sort_values(["patient", "lesion"]).reset_index(drop=True)


def stack(df, names, suffix_cols):
    return np.stack([df[[f"{n}:{c}" for c in suffix_cols]].to_numpy(float) for n in names], axis=1)


def badness(df, names, score):
    """(N, K) lower-is-better score: spread as is, the confidences peak / mass negated."""
    b = np.stack([df[f"{n}:{score}"].to_numpy(float) for n in names], axis=1)
    return b if score == "spread" else -b


def errors(df, names, radius, score="spread"):
    """name -> per-lesion error (mm) for the single runs and every rule over `names`. `score` breaks ties and is the
    fallback of agree / medoid; the best_<score> rules use each available score on its own."""
    truth = df[T].to_numpy(float)
    pts = stack(df, names, P)
    bad = badness(df, names, score)
    err = {n: np.linalg.norm(pts[:, k] - truth, axis=1) for k, n in enumerate(names)}
    err["oracle"] = np.min(np.stack([err[n] for n in names], axis=1), axis=1)
    for sc in ("spread", "peak", "mass"):
        b = badness(df, names, sc)
        if np.isfinite(b).any():
            err[f"best_{sc}"] = np.linalg.norm(min_spread(pts, b)[0] - truth, axis=1)
    err[f"agree_{radius:g}"] = np.linalg.norm(agree(pts, bad, radius)[0] - truth, axis=1)
    err["medoid"] = np.linalg.norm(medoid(pts, bad)[0] - truth, axis=1)
    return err


def boot_diff(e, base, patients, n_boot, seed=0):
    """Mean(e - base) and a 95% interval from resampling patients."""
    d = pd.Series(np.asarray(e) - np.asarray(base)).groupby(np.asarray(patients))
    sums, counts = d.sum().to_numpy(), d.size().to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), (n_boot, len(sums)))
    stats = sums[idx].sum(1) / counts[idx].sum(1)
    return sums.sum() / counts.sum(), *np.percentile(stats, [2.5, 97.5])


def table(err, patients, base, n_boot):
    rows = []
    for name, e in err.items():
        d, lo, hi = boot_diff(e, err[base], patients, n_boot) if name != base else (0.0, 0.0, 0.0)
        rows.append(dict(method=name, mean=e.mean(), median=np.median(e), cpm10=(e <= 10).mean(),
                         cpm20=(e <= 20).mean(), patient_mean=pd.Series(e).groupby(patients).mean().mean(),
                         diff_vs_base=d, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def md(df, index=True):
    """Markdown table without the optional tabulate package."""
    d = df.reset_index() if index else df
    fmt = lambda v: f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def show(df):
    f = df.copy()
    for c in ("cpm10", "cpm20"):
        f[c] = (100 * f[c]).map("{:.1f}%".format)
    f["diff_vs_base"] = [f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]" for d, lo, hi in zip(df.diff_vs_base, df.ci_lo, df.ci_hi)]
    print(md(f.drop(columns=["ci_lo", "ci_hi"]), index=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="NAME=predictions.csv (two or more)")
    ap.add_argument("--baseline", default="", help="run name to compare with (default: the first run)")
    ap.add_argument("--readout", default="hybrid_tta")
    ap.add_argument("--radius", type=float, default=5.0, help="agreement radius, mm (fixed before the run)")
    ap.add_argument("--out", default="")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--all-subsets", action="store_true", help="with more than 3 runs, also print every subset")
    ap.add_argument("--score", choices=["spread", "peak", "mass"], default="spread",
                    help="tie-break and fallback score of agree / medoid (fixed before the run)")
    a = ap.parse_args()
    runs = [r.split("=", 1) for r in a.run]
    names = [n for n, _ in runs]
    assert len(names) >= 2 and len(set(names)) == len(names), "need two or more runs with distinct names"
    base = a.baseline or names[0]
    df = load(runs, a.readout)
    patients = df["patient"].to_numpy()
    print(f"{len(df)} lesions, {len(set(patients))} patients, readout {a.readout}, baseline {base}\n")

    sizes = range(2, len(names) + 1) if len(names) <= 3 or a.all_subsets else [len(names)]
    for k in sizes:
        for subset in combinations(names, k):
            if base not in subset:
                continue
            print(f"### Windows: {', '.join(subset)}")
            show(table(errors(df, list(subset), a.radius, a.score), patients, base, a.boot))
            print()

    err = errors(df, names, a.radius, a.score)
    start = np.linalg.norm(df[[f"{base}:{c}" for c in C]].to_numpy(float) - df[T].to_numpy(float), axis=1)
    b = pd.cut(start, BINS, right=False)
    print(f"### All windows, mean error by the start error of {base} (mm)")
    by = pd.DataFrame(err).groupby(b, observed=False).mean()
    by.insert(0, "n", pd.Series(b).value_counts(sort=False).to_numpy())
    print(md(by.rename_axis("start bin")), "\n")

    print("### Sensitivity only: agree at other radii, all windows (do not pick the radius from this)")
    pts = stack(df, names, P)
    spr = badness(df, names, a.score)
    for r in (3.0, 5.0, 10.0):
        p, size = agree(pts, spr, r)
        e = np.linalg.norm(p - df[T].to_numpy(float), axis=1)
        print(f"radius {r:g} mm: mean {e.mean():.2f}, median {np.median(e):.2f}, "
              f"agreement on {(size >= 2).mean():.1%} of lesions")

    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        res = df[["patient", "lesion"]].copy()
        res["start_" + base] = start
        for n, e in err.items():
            res[f"err_{n}"] = e
        for n in names:
            for c in ("spread", "peak", "mass"):
                res[f"{c}_{n}"] = df[f"{n}:{c}"].to_numpy()
        res["agree_size"] = agree(pts, spr, a.radius)[1]
        res.to_csv(out / "multi_window_lesions.csv", index=False, float_format="%.3f")
        print(f"\nWrote {out / 'multi_window_lesions.csv'}")


if __name__ == "__main__":
    main()
