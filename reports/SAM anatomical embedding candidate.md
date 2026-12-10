# SAM / UAE point match as a Team 1 candidate (option 4)

This report tests option 4 of [Window placement alternatives](Window%20placement%20alternatives.md). We add an anatomical-embedding point match as a new Team 1 candidate centre. We need a candidate that fails for different reasons than intensity registration.

Result: the fixed-point read-out of UAE (`sam_fp`) is better than the current Team 1 centre `hybrid_ugi_local` on train and on val. It is a good candidate, and it is also a good centre alone:

| Split | Method | Mean (mm) | Median (mm) | CPM@10 | Inside window |
|---|---|---|---|---|---|
| train | `hybrid_ugi_local` | 10.92 | 5.08 | 73.3% | 97.7% |
| train | `sam_fp` | **9.05** | **5.03** | **80.7%** | **98.6%** |
| val | `hybrid_ugi_local` | 10.75 | 6.71 | 63.0% | 100.0% |
| val | `sam_fp` | **8.73** | **5.89** | **72.1%** | 100.0% |

We did not use the test split.

Source: jobs 4390461 to 4390603 and 4390714 to 4390716 on the cluster (2026-12-10). Code: `scripts/team1_sam.py`, `scripts/team1_sam_eval.py`, `scripts/team1_oracle.py`. Output: `/gpfs/helios/projects/ml_project_lesion_tracking/scratch/team1_sam/`.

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

## Limits

- The val split has only 29 far-start lesions. The val numbers for the far bins have a large uncertainty.
- The README of the SAM repository says that SAM is less accurate in bowel, muscle, fat and skin. We did not measure the error by organ.
- We used the default settings of the official code (2 mm grid, 5×5×5 query points, 4 iterations). We did not tune them.
- We did not run the joint pipeline (Team 1 + Team 2) with a SAM centre.

## Next steps

1. Make `sam_fp` the Team 1 centre, or gate between `sam_fp` and the hybrid with the SAM score. Pick the rule on train only.
2. Add `sam`, `sam_fp` and their scores to the candidate set of the option 3 selector.
3. Run the joint val evaluation with the new centre. Compare it with row 24 (N3) in [Experiments](../docs/wiki/Experiments.md).
4. Rerun the oracle with the cropped uniGradICON centres (option 2) when they are ready.

## How to reproduce

The cluster has the venv (`~/venvs/sam`, Python 3.9, torch 1.9.0+cu111, mmcv-full 1.4.7, mmdet 2.20.0). It also has the repository with the weights in `scratch/sam_uae/`. `scripts/team1_sam_setup.sh` installs them again. Deploy the code with `git archive`, then run these commands from the deployed folder:

```bash
CHECK=3 sbatch scripts/team1_sam.sbatch
```

```bash
sbatch --array=0-3 scripts/team1_sam.sbatch
```

```bash
sbatch --dependency=afterok:<array job id> -t 2:00:00 scripts/team1_sam.sbatch
```

For the oracle, copy `lesions.csv` and `centres/*.csv` of the Team 1 folder into a scratch folder, and add `sam.csv` and `sam_fp.csv`. Do not use symlinks: with a symlink, a write can change `data/team1`. Then run `scripts/team1_oracle.sbatch` with `T1` and `OUT` set to the scratch folder, and `scripts/team1_sam_eval.py` on the two `oracle_lesions.csv` files.
