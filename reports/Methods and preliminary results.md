# Longitudinal CT lesion localisation: methods and preliminary results

University of Tartu, Machine Learning course project (Fall 2026).
Team: Kristian Tamm, Karl Väärtnõu, Imre Saks, Gerdo Germann. Status as of 2026-11-13.

## 1. Task and evaluation protocol

**Input:** a baseline (BL) and a follow-up (FU) CT of the same patient, plus one BL lesion's centre and instance mask.
**Output:** that lesion's centre in the FU scan, in physical patient coordinates (mm).
The task is localisation only; we do no segmentation.

**Error:** `d = ‖p̂_FU − p_FU‖₂` in mm. The true FU centre is the dataset's `cog_fu` (FU mask centre of gravity), converted
from voxel indices to SimpleITK physical coordinates.

| Metric | Definition |
|---|---|
| Mean, median | Over lesions (lesion-level). We also report the per-patient mean: the mean of patient means. |
| MEDx / MEDy / MEDz | Mean absolute error per axis (x = left-right, y = anterior-posterior, z = head-feet) |
| CPM@5 / @10 / @20 | Share of lesions with `d` ≤ 5 / 10 / 20 mm |
| In window@56 | Share of lesions whose start point lies within 56 mm of the truth on every axis, so the lesion is inside the 128 mm patch the network sees (64 mm half-width minus an 8 mm margin) |

## 2. Data

- **Dataset:** the public Longitudinal-CT dataset from University Hospital Tübingen ([Scientific Data 2026](https://www.nature.com/articles/s41597-026-07466-y), [download](https://fdat.uni-tuebingen.de/records/qe950-g4h94)). It contains whole-body CT of metastatic melanoma patients, one BL/FU pair per patient, with instance masks and a per-lesion CSV.
- **Lesions kept:** `topology_class` UNCHANGED or MERGING, `linking_unclear` false, and both `cog_bl` and `cog_fu` present.
  - This drops DISAPPEARING and NEWLY APPEARING lesions, since they have no BL-to-FU correspondence.
  - A MERGING lesion keeps its own `cog_fu` as the target. In this dataset every lesion of a merge group shares one `cog_fu`.
  - 2,669 lesions remain.
- **Split:** the official `data_split.json`, at patient level, never mixed between splits:

  | Split | Patients | Lesions (alignment eval) | Lesion pairs (localisation network) |
  |---|---|---|---|
  | train | 227 | 2,173 | 2,159 |
  | val | 28 | 208 | 207 |
  | test | 29 | 288 | 286 |

  - The network's pairs drop a few lesions whose mask is empty after resampling.
  - All model selection used val. Test was evaluated once, with a frozen configuration (job 3597516).
- **Validation caveat:** one val patient contributes 24% of the val lesions and another 13%. Differences below about 0.7 mm on val are within noise.

## 3. Method

The pipeline has two independent stages:

```
BL + FU scans, BL lesion ──► Stage 1: alignment ──► FU window centre c ──► crop 128 mm patches ──► Stage 2: Siamese network ──► offset Δ
                                                                                                                     p̂ = c + Δ
```

We split the problem in two because a single 3D CNN that regressed the offset directly from BL and FU patches did not
beat predicting zero (val 14.37 vs 14.51 mm).

### 3.1 Stage 1: placing the window (no training)

- **Methods tried, simple to complex:**
  - rigid and affine whole-scan registration (SimpleITK, Mattes MI in a body mask, 8→4→2 mm, multi-start)
  - affine plus a rigid correction in a 160 mm cube around each lesion ("local")
  - organ-landmark shifts from TotalSegmentator masks
  - B-spline (8³ grid)
  - uniGradICON (pretrained, zero-shot), with and without 50 steps of instance optimisation
- **Selected: hybrid.** Use uniGradICON + IO50 when it lies within 25 mm of the local rigid result; otherwise use the local rigid result. No FU label enters this decision.
- **How settings were chosen:** on train only; methods were compared on val.

| Stage 1 method, val (208 lesions) | Mean | Median | CPM@10 | CPM@20 | In window@56 |
|---|---|---|---|---|---|
| Dataset `cog_propagated` (BL position when missing) | 142.4 | 11.44 | 46.2% | 63.5% | 89.4% |
| Affine | 15.42 | 11.58 | 45.2% | 75.5% | 99.5% |
| Affine + local rigid | 12.28 | 9.36 | 53.8% | 85.1% | 100% |
| uniGradICON + IO50 | 38.77 | 7.73 | 56.7% | 71.2% | 87.0% |
| **Hybrid (selected)** | **10.75** | **6.71** | **63.0%** | **86.1%** | **100%** |

### 3.2 Stage 2: finding the lesion in the patch

- **Patches:**
  - Both patches are 64³ voxels at 2 mm, so each covers 128 mm.
  - The axes follow the patient coordinate system.
  - Intensities are clipped to HU [−1000, 400] and scaled to [0, 1].
  - The BL patch is centred on the BL lesion. The FU patch is centred on the window centre.
- **Network:** a Siamese network with 4.0 M parameters, trained from scratch.
  - **Encoder:** one shared encoder with the ResEnc-L layout (stem plus stages 0–2), applied to BL and FU separately. It takes CT only, with InstanceNorm.
  - **Features:** we use the 4 mm and 8 mm stages, each projected to 32 channels and L2-normalised.
  - **Three cosine-similarity maps** are summed into logits over a 32³ grid of 4 mm cells:
    - a 5³-cell (20 mm) BL template around the lesion, cross-correlated with the FU 4 mm map
    - the mean BL feature inside the BL lesion mask (a size-invariant template), compared with every FU cell
    - a 3³-cell (24 mm) template on the 8 mm stage, upsampled ×2
  - **Readout:** softmax over the 32³ cells, then soft-argmax gives Δ in mm. At test time we average over all 8 axis flips (flip TTA).
  - The coarse 8 mm map gave the largest single gain: 5.55 → 4.44 mm on val with simulated windows.
- **Loss:** `‖Δ̂ − Δ‖ / 8 mm + 0.5 · (−log Σ_{v ∈ FU mask} p(v))`, i.e. the Euclidean distance plus a term that rewards softmax mass inside the FU lesion mask. The FU mask is used only by the loss, never as an input.
- **Training windows:** the FU window is re-cut every epoch. Its offset from the true lesion is drawn from a mixture:
  - 40%: N(0, 8 mm) per axis
  - 40%: a bootstrapped Team 1 residual vector from the train split
  - 20%: uniform within ±56 mm
  - Additionally, 20% of windows are centred on or between neighbouring FU lesions, with a penalty on softmax mass inside other lesions' masks.
- **Augmentation (train only):**
  - Offline: 4 copies per lesion, with independent BL and FU rotations (±15°) and scales (0.9–1.1).
  - Online: random axis flips.
- **Optimisation:**
  - AdamW, lr 3e-4, 10% warmup then cosine decay, batch 16, 25 epochs.
  - Weight EMA with decay 0.999; the last EMA checkpoint is used.
  - Trained on one V100.
  - Final run: job 3528825.

## 4. Results on the held-out test set (288 lesions, 29 patients, evaluated once)

| Method | Mean | Median | Per-patient mean | MEDx | MEDy | MEDz | CPM@5 | CPM@10 | CPM@20 |
|---|---|---|---|---|---|---|---|---|---|
| Dataset `cog_propagated` (BL position when missing) | 25.38 | 4.90 | 19.44 | 2.89 | 4.43 | 22.59 | 52.4% | 74.0% | 89.2% |
| Stage 1 hybrid only | 8.89 | 4.80 | 8.93 | 3.00 | 4.54 | 5.52 | 51.0% | 75.0% | 88.9% |
| Stage 2 on `cog_propagated` windows | 22.87 | 2.65 | 16.99 | 2.68 | 3.22 | 20.90 | 74.3% | 85.8% | 92.0% |
| **Stage 1 hybrid + Stage 2 (flip TTA)** | **6.16** | **2.51** | **6.59** | **2.16** | **3.18** | **3.63** | **72.9%** | **87.8%** | **94.4%** |

All errors are in mm.

- **Window coverage:** the hybrid window contains the lesion (window@56) for 98.6% of test lesions; `cog_propagated` does for 96.2%.
- **Missing `cog_propagated`:** 9 test lesions have no propagated point and fall back to the BL position. This, plus a few gross misses, drives that row's large mean and MEDz.
- **One prediction failure:** in the final row, one lesion fell back to the hybrid centre. We are still checking it.
- **Stage 2 with simulated windows** (no real alignment): with the stored N(0, 8 mm) offsets on the 286 test pairs, the result is 4.55 mm mean, 2.15 mm median and 89.5% CPM@10.
  - On val, the same model gave a joint mean of 6.67 mm on real hybrid windows, against 5.40 mm with simulated windows.
  - So simulated-window numbers overstate pipeline accuracy by about 1.3 mm on the mean.

**Error by how far the window starts from the truth (test, mean error in mm):**

| Start error | n | Stage 1 only | Stage 1 + Stage 2 |
|---|---|---|---|
| 0–10 mm | 216 | 4.03 | 2.79 |
| 10–20 mm | 40 | 14.03 | 7.60 |
| 20–30 mm | 21 | 24.04 | 12.15 |
| 30–40 mm | 4 | 35.76 | 33.27 |
| ≥ 40 mm | 7 | 68.72 | 68.43 |

- **Where Stage 2 helps:** it roughly halves the error whenever the window starts within 30 mm.
- **Where the mean comes from:** the 11 lesions that start more than 30 mm off are almost untouched, and they account for most of the remaining mean.
- **Where misses land:** of the 35 misses over 10 mm, 34% fall inside the correct FU lesion and 3% fall inside a different lesion (swaps). The first group is the network finding the right lesion but not its centre of gravity.

## Code and logs

- Pipeline: `src/lesionloc/` (`registration.py`, `alignment.py`, `model.py`, `prediction.py`, `pipeline.py`, `joint_eval.py`)
- Experiment log: `docs/wiki/Experiments.md`
- Test run log: `logs/test-3597516.out`
