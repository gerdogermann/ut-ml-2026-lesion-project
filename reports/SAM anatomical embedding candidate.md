# SAM / UAE point match as a Team 1 candidate (option 4)

This report tests option 4 of [Window placement alternatives](Window%20placement%20alternatives.md). We add an anatomical-embedding point match as a new Team 1 candidate centre. We need a candidate that fails for different reasons than intensity registration.

Result: the fixed-point read-out of UAE (`sam_fp`) places the window better than the current Team 1 centre `hybrid_ugi_local` on train and on val. It is also the best single method on the lesions where the hybrid starts far off:

| Split | Method | Mean (mm) | Median (mm) | CPM@10 | Inside window |
|---|---|---|---|---|---|
| train | `hybrid_ugi_local` | 10.92 | 5.08 | 73.3% | 97.7% |
| train | `sam_fp` | **9.05** | **5.03** | **80.7%** | **98.6%** |
| val | `hybrid_ugi_local` | 10.75 | 6.71 | 63.0% | 100.0% |
| val | `sam_fp` | **8.73** | **5.89** | **72.1%** | 100.0% |

But a better start does not give a better joint result. With the Team 2 model of row 24 (N3), the joint val error with a `sam_fp` start is 6.94 mm. With the hybrid start, it is 6.67 mm. The difference is not significant (see [Joint evaluation](#joint-evaluation-team-1--team-2-val)). So use `sam_fp` as an extra candidate and as a confidence signal, not as a replacement for the hybrid.

We did not use the test split.

Source: jobs 4390461 to 4390603, 4390714 to 4390716, and 4390818 to 4390819 on the cluster (2026-12-10). Code: `scripts/team1_sam.py`, `scripts/team1_sam_eval.py`, `scripts/team1_oracle.py`. Output: `/gpfs/helios/projects/ml_project_lesion_tracking/scratch/team1_sam/`.

## Method

- **Code and weights.** We use the official code of Bai et al. ([UAE, arXiv 2311.15111](https://arxiv.org/abs/2311.15111)), which also contains SAM ([Yan et al., arXiv 2012.02383](https://arxiv.org/abs/2012.02383)). The repository is [alibaba-damo-academy/self-supervised-anatomical-embedding-v2](https://github.com/alibaba-damo-academy/self-supervised-anatomical-embedding-v2) at commit `035bbfc` (MIT licence). The weights are `SAMv2_iter_20000.pth` (UAE-S) from ModelScope (`viggin/Self-supervised_Anatomical_Embeddings`, v1.0.0). UAE-S covers CT from the head and neck to the pelvis. We did no training.
- **Embedding.** For each scan, the official `read_image` resamples the whole scan to 2 mm. The network gives three embeddings for each voxel: fine (local), coarse (global) and semantic. Some wide scans do not fit on a 32 GB V100. For these scans, we embed in z chunks with 64 mm of context on each side. On test scans, the chunked and whole-scan embeddings agree (mean cosine 1.0000).
- **Search.** For each lesion, we take the embedding at the BL lesion centre and search the full FU scan. We use no registration start. There are two read-outs:
  - `sam`: the official nearest neighbour. It takes the mean of the fine, coarse and semantic similarity maps, and then the maximum.
  - `sam_fp`: the official fixed-point step ("structural inference"). It matches 125 points around the BL centre from BL to FU and back. Then it keeps the consistent pairs, fits an affine model with an outlier-resistant regression (statsmodels RLM), and moves the centre with it.
- **Checks.** Our conversion from mm to the official voxel grid agrees with `read_image` on 1500 of 1500 test voxels. A BL lesion centre matched against its own BL scan comes back within 1–4 mm.
- **Cost.** One V100 GPU needs about 10 s for each patient. With 4 GPUs, the longest shard of the train+val run took about 13 min.

Both files cover all 2381 train+val lesions. They have the same format as the other centres files.

## Results by start bin

The start bin is the error of `hybrid_ugi_local`. Each cell gives the mean error (mm) and the share within 10 mm.

| Split | Start bin | n | Hybrid | `sam` | `sam_fp` |
|---|---|---|---|---|---|
| train | 0–10 mm | 1592 | 4.09 | 6.71 / 84.5% | 4.93 / 94.7% |
| train | 10–20 mm | 331 | 13.75 | 13.54 / 48.0% | 10.80 / 54.1% |
| train | 20–30 mm | 95 | 24.56 | 19.83 / 40.0% | 16.72 / 37.9% |
| train | 30–40 mm | 53 | 34.34 | 32.68 / 26.4% | 26.61 / 32.1% |
| train | ≥ 40 mm | 102 | 83.55 | 65.48 / 11.8% | 51.41 / 12.7% |
| val | 0–10 mm | 131 | 4.49 | 12.68 / 71.8% | 5.73 / 86.3% |
| val | 10–20 mm | 48 | 13.47 | 15.89 / 45.8% | 10.02 / 60.4% |
| val | 20–30 mm | 18 | 24.04 | 57.58 / 27.8% | 16.57 / 22.2% |
| val | 30–40 mm | 2 | 34.94 | 27.81 / 50.0% | 17.09 / 50.0% |
| val | ≥ 40 mm | 9 | 55.34 | 27.49 / 33.3% | 27.93 / 33.3% |

In the 0–10 mm bin, the hybrid is better. Where the hybrid starts 10 mm or more off, `sam_fp` is better in every bin.

The plain nearest neighbour (`sam`) has outliers. Its val mean is 18.09 mm, but its median is 6.05 mm. So use `sam_fp`, not `sam`, as the main SAM centre.

## Far starts: the hybrid starts 20 mm or more off

| Method | Train ≤ 10 mm | Train ≤ 20 mm | Val ≤ 10 mm | Val ≤ 20 mm |
|---|---|---|---|---|
| `ugi_io50` | 14.8% | 20.8% | 17.2% | 24.1% |
| `local` | 4.0% | 10.4% | 6.9% | 20.7% |
| `affine` | 4.8% | 13.6% | 6.9% | 10.3% |
| `sam` | 25.6% | 37.6% | 31.0% | 41.4% |
| `sam_fp` | 26.4% | 40.4% | 27.6% | 58.6% |

There are 250 such lesions in train and 29 in val. On these lesions, SAM is the best single method. It brings about twice as many lesions within 20 mm as `ugi_io50`, the best existing method here.

## Oracle gain

The oracle takes the best candidate for each lesion. It uses the truth, so it is a ceiling, not a method. "Base" uses the existing candidates. "+ both" adds `sam` and `sam_fp`.

| Split | Candidates | Oracle mean (mm) | Oracle ≤ 10 mm | SAM is closest |
|---|---|---|---|---|
| train | base | 6.64 | 85.6% | – |
| train | + `sam` | 5.81 | 88.4% | 24.0% |
| train | + `sam_fp` | 5.93 | 88.1% | 24.9% |
| train | + both | 5.51 | 89.2% | 35.3% |
| val | base | 6.60 | 83.7% | – |
| val | + `sam` | 5.54 | 88.9% | 27.4% |
| val | + `sam_fp` | 5.77 | 88.5% | 29.3% |
| val | + both | 5.27 | 90.4% | 39.4% |

The largest gain is in the 10–20 mm bin. On val, the share within 10 mm goes from 64.6% to 87.5% with both SAM files. In the ≥ 40 mm bin it goes from 22.2% to 44.4%. The ≥ 40 mm bin has only 9 lesions.

## Shared failures

A failure is an error above 25 mm. Phi is the correlation between the two failure flags (0 = independent, 1 = the same lesions).

| Split | SAM method | Reference | Reference fails | SAM fails | SAM fails if the reference fails | SAM fails if the reference is OK | Phi |
|---|---|---|---|---|---|---|---|
| train | `sam_fp` | `ugi_io50` | 16.2% | 6.6% | 31.8% | 1.8% | 0.45 |
| train | `sam_fp` | `hybrid_ugi_local` | 9.2% | 6.6% | 58.8% | 1.4% | 0.67 |
| val | `sam_fp` | `ugi_io50` | 20.7% | 4.8% | 16.3% | 1.8% | 0.27 |
| val | `sam_fp` | `hybrid_ugi_local` | 8.2% | 4.8% | 41.2% | 1.6% | 0.51 |
| train | `sam` | `ugi_io50` | 16.2% | 10.9% | 35.5% | 6.2% | 0.35 |
| val | `sam` | `ugi_io50` | 20.7% | 23.1% | 39.5% | 18.8% | 0.20 |

- **SAM and uniGradICON fail mostly on different lesions.** `sam_fp` succeeds on 68% (train) and 84% (val) of the `ugi_io50` failures. The oracle job showed that most `ugi_io50` failures occur when the BL and FU scans cover different z ranges. We did not check this again for the SAM subset.
- **The failures are not independent.** When the hybrid fails, `sam_fp` also fails in 59% (train) and 41% (val) of the cases. These are probably lesions that are hard for every method, for example large lesion changes or lesions with few anatomical landmarks. We did not examine these lesions one by one.

## The SAM score is a usable confidence

`sam_fp` gives a similarity score for each lesion (the mean over the consistent pairs). The score predicts the error (Spearman −0.36 on train and on val):

| Split | Score quartile | Median score | Mean error (mm) | ≤ 10 mm | > 25 mm |
|---|---|---|---|---|---|
| train | lowest | 0.872 | 16.45 | 61.4% | 17.7% |
| train | highest | 0.952 | 4.66 | 93.9% | 0.6% |
| val | lowest | 0.858 | 12.09 | 61.5% | 9.6% |
| val | highest | 0.945 | 6.46 | 82.7% | 1.9% |

A selector (option 3) can use this score as a label-free feature. The agreement between `sam` and `sam_fp` is another feature. They agree within 10 mm on 80% (train) and 68% (val) of the lesions.

## Joint evaluation (Team 1 + Team 2, val)

We ran `scripts/evaluate_joint.py` two times on val. Both runs use the frozen Team 2 model of row 24 (N3, job 3528825, `last.pt`) with flip TTA and `--two-pass`, as in row 24. Run A uses `sam_fp` as the Team 1 centre. Run B uses the current hybrid again, as a paired baseline. Run B gives the same numbers as row 24, so the setup is the same.

| Team 1 centre | Start mean (mm) | Joint TTA mean (mm) | Joint TTA median (mm) | Joint CPM@10 | Patient mean (mm) | Two-pass gated mean (mm) |
|---|---|---|---|---|---|---|
| `hybrid_ugi_local` (row 24 again) | 10.75 | **6.67** | 2.93 | 78.4% | 6.18 | **6.73** |
| `sam_fp` | **8.73** | 6.94 | **2.76** | **78.8%** | **6.03** | 7.11 |

The paired difference of the joint TTA error (`sam_fp` − hybrid) is +0.27 mm. The 95% bootstrap interval over patients is −0.52 to +0.70 mm, so the difference is not significant. The `sam_fp` start is better by 2.02 mm (interval −5.90 to +0.06 mm), but Team 2 removes most of that gain.

The joint error depends on which start is near the truth (start within 10 mm):

| Group | n | Start, `sam_fp` | Start, hybrid | Joint, `sam_fp` start | Joint, hybrid start |
|---|---|---|---|---|---|
| Both near | 113 | 4.43 | 4.15 | 3.09 | 2.93 |
| Only `sam_fp` near | 37 | 5.63 | 18.46 | **3.72** | 5.48 |
| Only hybrid near | 18 | 13.92 | 6.64 | 11.39 | **7.95** |
| Both far | 40 | 21.41 | 24.11 | 18.80 | 17.76 |

- From a far start, Team 2 reduces the error more for the hybrid than for `sam_fp`. For example, in the "both far" group the hybrid start is farther off, but its joint error is lower.
- A possible cause: a `sam_fp` miss lands on a point that looks like the right anatomy, and Team 2 then keeps it. Also, Team 2 learned its offsets from training windows that used the hybrid's error distribution (rows 21–24). We did not test these causes.
- The 8 lesions with the largest increase add 102 mm. The net increase over all 208 lesions is 56 mm. Thus the result depends on a small number of lesions.

So a rule that picks between the two starts can help. The "only `sam_fp` near" group gains 1.8 mm, and the "only hybrid near" group loses 3.4 mm when it uses `sam_fp`. A selector must find these groups without labels, for example with the SAM score.

Note: `~/venvs/lesion` on the cluster cannot load the row 24 checkpoint any more, because `dynamic_network_architectures` is missing. We used `~/venvs/lesionlocator` (same torch 2.14.1+cu126, with that package). We did not change either venv.

## Several SAM peaks (top 5)

`team1_sam.py --peaks 5` keeps the 5 highest local maxima of the `sam` similarity map over the full FU scan. Each peak is more than 20 mm from all higher peaks. Rank 1 is the `sam` point. Each peak also gets a fixed-point refinement. In this refinement, the BL→FU search stays in a 20 mm sphere around the peak. The FU→BL search uses the full BL scan.

- Output: `scratch/team1_sam/peaks/sam_peaks.csv` and `centres/sam_peak1.csv` .. `sam_peak5.csv`. A centre file uses the refined point when the refinement found one (column `source` = `fp`), else the raw peak (`peak`).
- The refinement found no point for 137 of 11905 peaks. All lesions had 5 separate peaks.
- The refined point is a median of 22.1 mm from its own peak. The last step of the official method (an affine shift) can move the point out of the 20 mm sphere.

Recall@K: the share of lesions with at least one of the top K points within 10 mm or 20 mm of the FU lesion. "Far" means that the hybrid starts 20 mm or more off.

| Split, lesions | K | Peak ≤ 10 | Peak ≤ 20 | Refined ≤ 10 | Refined ≤ 20 |
|---|---|---|---|---|---|
| train, all (2173) | 1 | 72.2% | 85.6% | 77.6% | 89.6% |
| | 3 | 76.9% | 92.2% | 85.0% | 93.3% |
| | 5 | 78.0% | 93.6% | 86.8% | 94.4% |
| train, far (250) | 1 | 25.6% | 37.6% | 24.8% | 37.2% |
| | 3 | 34.0% | 52.4% | 32.8% | 48.8% |
| | 5 | 36.4% | 56.8% | 35.6% | 55.2% |
| val, all (208) | 1 | 60.1% | 70.7% | 65.4% | 79.8% |
| | 3 | 66.3% | 80.8% | 76.9% | 90.4% |
| | 5 | 69.7% | 88.0% | 83.7% | 93.3% |
| val, far (29) | 1 | 31.0% | 41.4% | 27.6% | 48.3% |
| | 3 | 44.8% | 55.2% | 44.8% | 58.6% |
| | 5 | 55.2% | 72.4% | 58.6% | 69.0% |

`scripts/team1_sam_peaks_eval.py` gives all K from 1 to 5.

- Rank 1 is more than 10 mm off, but another rank is within 10 mm: raw peaks 5.8% train, 9.6% val. Refined points 9.2% train, 18.3% val.
- The nearest raw peak is not rank 1 for 17.8% of train lesions and 27.9% of val lesions. For the refined points, the value is 65–70%. Refined points from different peaks can go to nearly the same place. Then the nearest of them can be a rank other than 1 by a small distance. The row above is a better measure of the gain.
- The refined rank 1 point (val 65.4% within 10 mm) is less accurate than `sam_fp` (72.1%). A probable cause is the 20 mm sphere, because `sam_fp` searches the full FU scan. We did not test this cause. Thus for one point, use `sam_fp.csv`, not `sam_peak1.csv`.
- On far starts, the top 5 contain a point within 20 mm for 57% (train) and 72% (val) of the lesions. The hybrid has none of these lesions within 20 mm. A selector or Team 2 must still find the right peak.

## Limits

- The val split has only 29 far-start lesions. The val numbers for the far bins have a large uncertainty.
- The README of the SAM repository says that SAM is less accurate in bowel, muscle, fat and skin. We did not measure the error by organ.
- We used the default settings of the official code (2 mm grid, 5×5×5 query points, 4 iterations). We did not tune them.
- The joint evaluation uses one Team 2 model (row 24). That model learned from windows with the hybrid's error distribution. A Team 2 model trained on `sam_fp` starts can give a different result.

## Next steps

1. Do not replace the hybrid with `sam_fp` alone: the joint result is not better (6.94 vs 6.67 mm).
2. Add `sam`, `sam_fp` and their scores to the candidate set of the option 3 selector. A rule that uses `sam_fp` only when the hybrid is probably far off can gain up to 1.8 mm on 37 val lesions. Pick the rule on train only.
3. Rerun the oracle with the cropped uniGradICON centres (option 2) when they are ready.

## How to reproduce

The cluster has the venv (`~/venvs/sam`, Python 3.9, torch 1.9.0+cu111, mmcv-full 1.4.7, mmdet 2.20.0). It also has the repository with the weights in `scratch/sam_uae/`. `scripts/team1_sam_setup.sh` installs them again (on the login node, because it only downloads and installs). Deploy the code with `git archive`, then run these commands from the deployed folder:

```bash
CHECK=3 sbatch scripts/team1_sam.sbatch
```

```bash
sbatch --array=0-3 scripts/team1_sam.sbatch
```

```bash
sbatch --dependency=afterok:<array job id> -t 2:00:00 scripts/team1_sam.sbatch
```

For the top 5 peaks, use a new `OUT` folder (the script does not write peaks into a folder that has `centres/sam.csv`):

```bash
PEAKS=5 OUT=<scratch>/team1_sam/peaks sbatch --array=0-3 scripts/team1_sam.sbatch
```

Then run the collect job with the same `PEAKS` and `OUT`. Copy `sam_peaks.csv`, `lesions.csv` and `centres/hybrid_ugi_local.csv` to your computer and run `scripts/team1_sam_peaks_eval.py` on them.

For the oracle, copy `lesions.csv` and `centres/*.csv` of the Team 1 folder into a scratch folder, and add `sam.csv` and `sam_fp.csv`. Do not use symlinks: with a symlink, a write can change `data/team1`. Then run `scripts/team1_oracle.sbatch` with `T1` and `OUT` set to the scratch folder, and `scripts/team1_sam_eval.py` on the two `oracle_lesions.csv` files. The eval script needs only small CSV files. Copy them with scp and run it on your own computer, not on the cluster. Do not run Python on the login node (UT HPC rules).