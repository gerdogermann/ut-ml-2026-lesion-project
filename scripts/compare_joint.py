"""Compare joint runs from their predictions.csv, without images or GPU: summary per run, paired patient-cluster
bootstrap against a reference run, prediction-averaging ensembles and risk-coverage on the TTA spread.

  python scripts/compare_joint.py --ref N0 N0=runs/3528821/joint N3=runs/3528825/joint --ensemble N0+N3
  python scripts/compare_joint.py N3=runs/3528825/joint --consensus hybrid_tta+propagated_tta+local_tta+ugi_io50_tta
  ... --extra-preds ll=runs/lesionlocator-val_3665083:ll_mask --consensus ugi_io50_tta+local_tta+ll

An ensemble averages the runs' predictions per lesion. That equals the checkpoint ensemble's offset average,
because every run starts from the same alignment centre.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lesionloc.joint_eval import by_start, paired_bootstrap, summarise

KEY = ["patient", "lesion"]
PRED = ["pred_x", "pred_y", "pred_z"]
TRUE = ["true_x", "true_y", "true_z"]


def read(path):
    p = Path(path)
    p = p / "predictions.csv" if p.is_dir() else p
    return pd.read_csv(p, dtype={"patient": str}), p


def load(path, method):
    d, p = read(path)
    d = d[d.method == method].copy()
    d["method"] = p.parent.name
    return d.set_index(KEY, drop=False)


def ensemble(frames, name):
    first = frames[0].copy()
    first[PRED] = np.mean([f.loc[first.index, PRED].to_numpy() for f in frames], axis=0)
    first["error_mm"] = np.linalg.norm(first[PRED].to_numpy() - first[TRUE].to_numpy(), axis=1)
    first["spread"] = np.nan
    first["status"] = np.where(np.all([f.loc[first.index, "status"] == "ok" for f in frames], axis=0), "ok", "fallback")
    first["method"] = name
    first[["label_pred", "label_true"]] = -1  # the averaged point has no mask label without the FU mask: hit_own n/a
    return first


def consensus(full, methods, name, radius=10.0, fallback="hybrid_tta"):
    """Multi-start agreement: per lesion, each candidate prediction (one per start point) gets a vote from every
    other candidate within `radius` mm; the most-voted one wins (ties: lower TTA spread) and the result is the mean
    of its cluster. No agreement at all keeps `fallback`. Rule and radius are fixed in advance, not tuned on val.
    Candidates without their own start (status != ok, or propagated with BL fallback) do not vote."""
    d = full[full.method.isin(methods)]
    valid = d.status.eq("ok") & ~(d.method.str.startswith("propagated") & ~d.has_propagated.astype(bool))
    out = full[full.method == fallback].set_index(KEY, drop=False).copy()
    out["votes"] = 0
    for key, g in d[valid].groupby(KEY):
        p = g[PRED].to_numpy(float)
        near = np.linalg.norm(p[:, None] - p[None], axis=2) <= radius
        votes = near.sum(1) - 1
        if key not in out.index or votes.max() == 0:
            continue
        spread = g.spread.fillna(np.inf).to_numpy()
        best = min(np.flatnonzero(votes == votes.max()), key=lambda i: spread[i])
        out.loc[key, PRED] = p[near[best]].mean(0)
        out.loc[key, "votes"] = votes[best]
    out["error_mm"] = np.linalg.norm(out[PRED].to_numpy(float) - out[TRUE].to_numpy(float), axis=1)
    out[["label_pred", "label_true"]] = -1  # consensus point has no mask label: hit_own n/a
    out["method"] = name
    return out


def add_extra(full, extra):
    """Append another model's predictions (e.g. LesionLocator) as candidate rows for --consensus. Lesions it lacks get
    no row; its `status` decides whether a row votes."""
    rows = extra[extra.set_index(KEY).index.isin(full.set_index(KEY).index)].copy()
    for col, value in (("has_propagated", True), ("spread", np.nan)):
        if col not in rows:
            rows[col] = value
    return pd.concat([full, rows[[c for c in full.columns if c in rows.columns]]], ignore_index=True)


def risk_coverage(d, coverages=(1.0, 0.9, 0.8, 0.7)):
    """Mean error on the most confident share of lesions (lowest TTA spread)."""
    order = d.sort_values("spread")
    return {f"mean@{int(c * 100)}%": order.error_mm.iloc[:max(1, round(c * len(d)))].mean() for c in coverages}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="name=dir-or-predictions.csv")
    ap.add_argument("--method", default="hybrid_tta")
    ap.add_argument("--ref", help="Run name for the paired comparison (default: first run)")
    ap.add_argument("--ensemble", nargs="*", default=[], help="Run names joined by '+', e.g. N0+N3")
    ap.add_argument("--consensus", nargs="*", default=[],
                    help="Methods of one predictions.csv joined by '+' (start points from evaluate_joint.py "
                         "--extra-centres); adds run 'NAME/cK' for every run and spec K")
    ap.add_argument("--radius", type=float, default=10.0, help="Agreement radius in mm for --consensus")
    ap.add_argument("--extra-preds", nargs="*", default=[], metavar="NAME=PATH:METHOD",
                    help="Rows of METHOD from another predictions.csv, added as candidate NAME for --consensus")
    a = ap.parse_args()

    runs, cons = {}, {}
    for item in a.runs:
        name, path = item.split("=", 1)
        runs[name] = load(path, a.method).assign(method=name)
        for k, spec in enumerate(a.consensus):
            full = read(path)[0]
            for item in a.extra_preds:
                extra_name, src = item.split("=", 1)
                src, method = src.rsplit(":", 1)
                extra = read(src)[0]
                full = add_extra(full, extra[extra.method == method].assign(method=extra_name))
            missing = set(spec.split("+")) - set(full.method)
            if missing:  # e.g. a single-start reference run: compare it, but without consensus
                print(f"{name}: no methods {sorted(missing)}, no consensus run {name}/c{k}")
                continue
            cons[f"{name}/c{k}"] = consensus(full, spec.split("+"), f"{name}/c{k}", a.radius)
    for k, spec in enumerate(a.consensus):
        print(f"c{k} = {spec}, radius {a.radius:g} mm")
    runs.update(cons)
    for spec in a.ensemble:
        runs[spec] = ensemble([runs[n] for n in spec.split("+")], spec)
    common = sorted(set.intersection(*(set(d.index) for d in runs.values())))
    runs = {k: d.loc[common] for k, d in runs.items()}

    cols = ["method", "n", "fallbacks", "Mean error", "Median error", "patient_mean_mm", "CPM@5", "CPM@10", "CPM@20",
            "hit_own", "worse_than_start"]
    summary = pd.concat([summarise(d.reset_index(drop=True)) for d in runs.values()])[cols]
    pd.set_option("display.width", 200)
    print(f"=== {a.method}, {len(common)} lesions, {runs[next(iter(runs))].patient.nunique()} patients ===")
    print(summary.round(3).to_string(index=False))

    ref = a.ref or next(iter(runs))
    print(f"\n=== paired vs {ref}: mean(other - ref) mm, 95% patient-cluster bootstrap CI; lesions better/worse by > 1 mm ===")
    rows = [dict(run=k, **paired_bootstrap(runs[ref].error_mm, d.error_mm)) for k, d in runs.items() if k != ref]
    print(pd.DataFrame(rows).round(2).to_string(index=False))

    print("\n=== mean error (mm) by start error |hybrid centre - truth| ===")
    print(by_start(pd.concat([d.reset_index(drop=True).assign(method=k) for k, d in runs.items()]))[0]
          .round(2).to_string())
    for k in cons:
        print(f"{k}: votes of the chosen cluster", runs[k].votes.value_counts().sort_index().to_dict())

    print("\n=== risk-coverage: mean error (mm) on the lowest-spread share of lesions ===")
    rc = [dict(run=k, **risk_coverage(d)) for k, d in runs.items() if d.spread.notna().all()]
    print(pd.DataFrame(rc).round(2).to_string(index=False))


def _self_check():
    idx = pd.MultiIndex.from_tuples([("p1", 1), ("p1", 2), ("p2", 1)], names=KEY)
    a, b = pd.Series([4.0, 6.0, 2.0], idx), pd.Series([2.0, 4.0, 2.0], idx)
    r = paired_bootstrap(a, b, n_boot=200)
    assert abs(r["delta"] + 4 / 3) < 1e-9 and r["lo"] <= r["delta"] <= r["hi"] and r["better"] == 2 and r["worse"] == 0
    # lesion 1: three starts agree near 0, hybrid is the outlier -> cluster mean; lesion 2: no agreement -> hybrid
    pts = {("hybrid_tta", 1): 50.0, ("a_tta", 1): 0.0, ("b_tta", 1): 3.0, ("propagated_tta", 1): 6.0,
           ("hybrid_tta", 2): 0.0, ("a_tta", 2): 30.0, ("b_tta", 2): 60.0, ("propagated_tta", 2): 90.0}
    full = pd.DataFrame([dict(patient="p1", lesion=l, method=m, status="ok", has_propagated=True, spread=1.0,
                              pred_x=x, pred_y=0.0, pred_z=0.0, true_x=0.0, true_y=0.0, true_z=0.0,
                              label_pred=0, label_true=0) for (m, l), x in pts.items()])
    c = consensus(full, ["hybrid_tta", "a_tta", "b_tta", "propagated_tta"], "c")
    assert np.allclose(c.loc[("p1", 1), PRED].to_numpy(float), [3, 0, 0]) and c.loc[("p1", 1), "votes"] == 2
    assert c.loc[("p1", 2), "pred_x"] == 0 and c.loc[("p1", 2), "votes"] == 0
    ll = full[full.method == "a_tta"].drop(columns=["has_propagated", "spread"]).assign(method="ll", pred_x=0.0)
    ll.loc[ll.lesion == 2, "status"] = "fallback_empty_mask"
    both = add_extra(full, ll)  # lesion 2: hybrid 0, ll at 0 but not ok -> still no agreement
    c = consensus(both, ["hybrid_tta", "a_tta", "b_tta", "ll"], "c")
    assert c.loc[("p1", 2), "votes"] == 0 and c.loc[("p1", 1), "votes"] == 2
    full.loc[full.method == "propagated_tta", "has_propagated"] = False  # BL-fallback start must not vote
    assert np.allclose(consensus(full, ["hybrid_tta", "a_tta", "b_tta", "propagated_tta"], "c")
                       .loc[("p1", 1), PRED].to_numpy(float), [1.5, 0, 0])


if __name__ == "__main__":
    _self_check()
    main()
