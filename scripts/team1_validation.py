"""Reproduce the paired Team 1 validation results from a saved joint predictions CSV."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lesionloc.annotations import KEEP, parse_xyz
from lesionloc.metrics import WINDOW_MARGIN_MM

KEY = ["patient", "lesion"]
METHODS = ["propagated", "hybrid", "hybrid_tta"]
PRED = ["pred_x", "pred_y", "pred_z"]
TRUE = ["true_x", "true_y", "true_z"]


def cohort(directory):
    splits = json.loads((directory / "data_split.json").read_text())
    patients = [pid for group in splits.values() for pid in group]
    if len(set(patients)) != len(patients):
        raise ValueError("Repeated patient in official split")
    tables = [pd.read_csv(directory / f"{pid}.csv").assign(patient=pid) for pid in splits["val"]]
    ann = pd.concat(tables, ignore_index=True).rename(columns={"lesion_id": "lesion"})
    disappearing = ann.topology_class.eq("DISAPPEARING") & ann.cog_fu.isna()
    visible = ann.topology_class.isin(KEEP) & ~ann.linking_unclear.eq(True)
    for col in ("cog_bl", "cog_fu"):
        visible &= ann[col].map(parse_xyz).notna()
    paired = ann[visible].set_index(KEY, verify_integrity=True).sort_index()
    return paired, len(tables), int(disappearing.sum())


def audit(pred, ann):
    if not pred.split.eq("val").all():
        raise ValueError("Expected validation predictions only")
    truth = None
    availability = ann.cog_propagated.map(parse_xyz).notna()
    errors = {}
    statuses = {}
    for method in METHODS:
        rows = pred[pred.method == method].set_index(KEY, verify_integrity=True).sort_index()
        if not rows.index.equals(ann.index):
            raise ValueError(f"{method}: keys differ from eligible official validation lesions")
        if not rows.has_propagated.eq(availability).all():
            raise ValueError(f"{method}: propagation flag disagrees with annotations")
        xyz = rows[PRED].to_numpy(float)
        target = rows[TRUE].to_numpy(float)
        if not (np.isfinite(xyz).all() and np.isfinite(target).all()):
            raise ValueError(f"{method}: nonfinite physical point")
        if truth is not None and not np.array_equal(target, truth):
            raise ValueError(f"{method}: inconsistent ground truth across methods")
        truth = target
        if rows.status.isna().any():
            raise ValueError(f"{method}: missing prediction status")
        statuses[method] = rows.status.ne("ok")
        errors[method] = pd.Series(np.linalg.norm(xyz - truth, axis=1), index=ann.index)
    if not statuses["propagated"].equals(~availability):
        raise ValueError("Propagation fallback status disagrees with annotations")
    return pd.DataFrame(errors), pd.DataFrame(statuses), availability


def paired_interval(diff):
    # Patient-cluster resampling from team2-training-data's paired_bootstrap.
    totals = diff.groupby(level="patient").agg(["sum", "count"]).to_numpy()
    idx = np.random.default_rng(0).integers(len(totals), size=(10000, len(totals)))
    samples = totals[idx].sum(axis=1)
    return np.percentile(samples[:, 0] / samples[:, 1], [2.5, 97.5])


def report(pred, ann):
    errors, fallback, available = audit(pred, ann)
    print("| Cohort | Method | Lesions | Patients | Fallbacks | Mean mm | Median mm | Within 10 mm |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    groups = {"All": errors, "Propagation available": errors[available],
              "Propagation missing": errors[~available]}
    for label, group in groups.items():
        for method in METHODS:
            d = group[method]
            if d.empty:
                continue
            print(f"| {label} | {method} | {len(d)} | {d.index.unique('patient').size} | "
                  f"{int(fallback.loc[d.index, method].sum())} | {d.mean():.2f} | {d.median():.2f} | "
                  f"{d.le(10).mean():.1%} |")
    print("\nPaired mean error reductions (mm), 95% patient-cluster bootstrap intervals")
    for label in ("All", "Propagation available"):
        group = groups[label]
        if group.empty:
            continue
        for before, after in zip(METHODS, METHODS[1:]):
            delta = group[before] - group[after]
            lo, hi = paired_interval(delta)
            print(f"{label}, {before} to {after}: {delta.mean():.2f} [{lo:.2f}, {hi:.2f}]")
    hybrid = pred[pred.method == "hybrid"]
    inside = np.abs(hybrid[PRED].to_numpy(float) - hybrid[TRUE].to_numpy(float)).max(axis=1) <= WINDOW_MARGIN_MM
    print(f"Hybrid centres within {WINDOW_MARGIN_MM:g} mm on every axis: {inside.sum()}/{len(inside)}")
    start, end = errors["hybrid"], errors["hybrid_tta"]
    far = start > 20
    print(f"Over 20 mm at hybrid start: {far.sum()}/{len(start)}; after refinement: {end.gt(20).sum()}/{len(end)}")
    if far.any():
        print(f"Mean on those same far starts: {start[far].mean():.2f} to {end[far].mean():.2f} mm")
    print(f"Crossing the 10 mm boundary after refinement: {((start > 10) & (end <= 10)).sum()} gained, "
          f"{((start <= 10) & (end > 10)).sum()} lost")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", help="Joint validation CSV or - for stdin")
    parser.add_argument("--annotations", type=Path, default=Path("data/lesion_csv"))
    args = parser.parse_args()
    pred = pd.read_csv(sys.stdin if args.predictions == "-" else args.predictions, dtype={"patient": str})
    ann, n_patients, n_disappearing = cohort(args.annotations)
    print(f"Official validation patients: {n_patients}; eligible lesions: {len(ann)}; "
          f"disappearing annotations without FU centre: {n_disappearing}\n")
    report(pred, ann)


if __name__ == "__main__":
    main()
