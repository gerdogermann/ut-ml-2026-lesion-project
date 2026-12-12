# Team 1 registration on the official validation cohort

Imre and Gerdo's hybrid registration placed all 208 eligible lesions inside the follow-up search window. The dataset supplied a propagated centre for 194 of them. On those same 194 lesions, switching to the hybrid reduced the observed mean error from 16.94 to 10.84 mm. Among the 14 lesions without a supplied centre, the hybrid put 8 within 10 mm of the target. These two comparisons distinguish accuracy from recovery after missing propagation.

## Methods and cohort

We mapped baseline lesion centres into follow-up physical space in millimetres. Each annotation selects a baseline and a follow-up volume by image ID, including patients with multiple volumes. Voxel coordinates use each selected volume's origin, spacing and direction. In the classical registration, the baseline image is fixed and the follow-up image is moving, so the resulting point transform maps baseline points to follow-up points. The local estimate uses whole-scan affine registration followed by rigid refinement in a 160 mm cube. The hybrid takes the uniGradICON estimate with 50 instance-optimisation steps when it agrees with the local estimate within 25 mm and otherwise takes the local estimate. Validation informed the 25 mm choice.

Of 30 official validation patients, 28 had eligible lesions. We included 200 unchanged and 8 merging lesions with clear correspondence and centres at both time points, including centres outside the search window. We counted 111 disappearing annotations with no follow-up centre separately. The 19 newly appearing annotations had no baseline target. Localisation on this cohort does not measure a model's ability to detect disappearance. The evaluation assumes the corresponding follow-up volume is specified.

## Paired results

All distances are Euclidean distances in physical millimetres. Within 10 mm includes the boundary. The last row uses the frozen N3 checkpoint with eight-flip averaging (job 3528825, experiment 24), which has archived per-lesion predictions.

| Method | Lesions | Patients | Mean mm | Median mm | Within 10 mm |
|---|---:|---:|---:|---:|---:|
| Unregistered baseline position¹ | 208 | 28 | 1094.64 | 984.11 | 0.0% |
| Dataset propagation, baseline position if missing | 208 | 28 | 142.35 | 11.44 | 46.2% |
| Team 1 hybrid registration | 208 | 28 | 10.75 | 6.71 | 63.0% |
| Team 1 hybrid + Team 2 N3 | 208 | 28 | 6.67 | 2.93 | 78.4% |

¹ The unregistered row comes from recorded experiment T1-0 in [Experiments](../docs/wiki/Experiments.md). The archived N3 file contains the other three rows. Baseline and follow-up scan origins can be far apart, which makes the unregistered physical point a weak reference.

| Same-lesion comparison | Lesions / patients | Dataset mean mm | Hybrid mean mm | Dataset within 10 mm | Hybrid within 10 mm |
|---|---:|---:|---:|---:|---:|
| Dataset supplied a centre | 194 / 28 | 16.94 | 10.84 | 49.5% | 63.4% |
| Dataset missing a centre, scored at the baseline position | 14 / 3 | 1880.19 | 9.56 | 0.0% | 57.1% |

The dataset provided centres for 93.3% of eligible lesions. The hybrid provided centres for 100%. All were within 56 mm of the target on every axis. That window criterion determines whether the target survives cropping. For precise localisation, only 131 of 208 hybrid centres were within a 10 mm Euclidean radius.

**Uncertainty.** We sampled whole patients with replacement 10,000 times (seed 0), keeping each sampled patient's lesions together. Each replicate estimates a lesion-weighted paired mean error reduction. Across all lesions the dataset-to-hybrid reduction was 131.60 mm (95% percentile interval 2.57 to 282.88). On the 194 available-centre cases it was 6.10 mm (−3.06 to 12.77). The latter interval includes zero. Only three patients contributed missing-centre cases, so their large recovery should be reported with that denominator.

**Residual errors.** N3 refinement reduced mean error by 4.08 mm on the same lesions (95% interval 1.48 to 8.70). It moved 41 lesions into the 10 mm radius and 9 out. Of 208 hybrid starts, 29 were more than 20 mm away. On those 29, refinement reduced the mean from 34.51 to 18.11 mm. Across the entire cohort, 16 predictions still exceeded 20 mm after refinement.

## Which result belongs in the submission?

- **Team 1 alone.** The hybrid achieved 10.75 mm validation mean. The table above measures the contribution of the hybrid and of N3 on identical lesions.
- **Alternative Team 1 registration.** The SAM fixed-point branch reports a lower starting mean (8.73 mm). With the same frozen N3 refiner, SAM gave 6.94 mm against 6.67 mm for the hybrid. The reported paired difference was +0.27 mm (95% interval −0.52 to +0.70). This experiment offers insufficient evidence to replace the hybrid before submission. See commit `8fd3124`, `reports/SAM anatomical embedding candidate.md`.
- **Later full pipeline.** The `team2-training-data` branch reports 6.01 mm validation mean and 85.6% within 10 mm for the four-checkpoint ensemble, multi-start consensus and LesionLocator vote. Its experiment log records **two test evaluations**. N3 gave 6.16 mm on the first. The later configuration gave 5.70 mm mean, 2.05 mm median and 88.9% within 10 mm on the second (288 lesions, 29 patients, one refinement fallback retained). These are existing branch-reported results, separate from the validation reanalysis above. See commit `8fcb0bf`, `docs/wiki/Experiments.md`, rows 27–30.

## Reproduce

From the repository root, NumPy and pandas suffice for the archived comparison. This reads the original predictions from the supplied Git history and reads annotations for validation patients only.

```bash
git show 1b3730b:runs/3528825/joint/predictions.csv | PYTHONPATH=src python scripts/team1_validation.py -
```

The script verifies the exact official patient/lesion keys, propagation availability and shared truth for each method, then recomputes distances from physical coordinates. The archived CSV SHA-256 is `98eb3e09c59ed67f7301bf9101aca0639bd069abedb6f72ad9bfe2010c238efa`.

To reproduce the raw Team 1 comparison on Rocket, submit from the project checkout with the project Python environment already active. The CPU job only reads the existing centres and writes the usual new SLURM output.

```bash
sbatch --partition=main --ntasks=1 --cpus-per-task=1 --mem=2G --time=00:05:00 --wrap='export PYTHONPATH=src; T1=/gpfs/helios/projects/ml_project_lesion_tracking/data/team1; python scripts/team1_eval.py "$T1/lesions.csv" "$T1/centres/bl.csv" "$T1/centres/propagated.csv" "$T1/centres/hybrid_ugi_local.csv"'
```

Append `--covered` to the Python command to restrict each split to lesions for which every method supplied a centre. The evaluator recognises both the original `propagated.csv` format and the explicit availability flag written by the updated producer.
