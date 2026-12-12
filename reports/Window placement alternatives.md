# Make the window placement fail less often, not more precise

The joint pipeline (row 24, N3) has a val mean error of 6.67 mm. Most of the error that Team 1 causes comes from a small number of lesions. 29 of 208 val lesions (14%) start 20 mm or more from the true FU centre. These lesions carry about 36% of the joint error. When Team 1 starts within 10 mm, the joint error is only 3.62 mm. So the median of Team 1 is good enough. The problem is the failures.

This report lists other ways to place the window, from cheap to expensive. The main recommendation is:

1. Measure first: find out if one of our existing centres files is already close for the far-start lesions (an "oracle" check).
2. Make uniGradICON fail less often: give it pre-aligned, cropped scans.
3. Replace the 25 mm distance gate with a learned selector over several candidate centres.
4. Add candidates that fail for different reasons than intensity registration: anatomical embeddings (SAM / UAE) and ConvexAdam.

Our own data supports items 1–3. Items 4 and later come from the literature. We did not test them on our data.

Source: own analysis of rows 18–25 and T1-0 to T1-5c in [Experiments](../docs/wiki/Experiments.md), the Team 1 code in `src/lesionloc/registration.py`, `scripts/team1_*.py`, and a literature search (2026-12-09).

## Where the window error comes from

The table uses the start bins of row 24 (N3, TTA). The 10–20 mm bin mean is not in the log. We calculated it from the total (6.67 mm × 208 lesions) minus the other bins. It includes the 2 lesions of the 30–40 mm bin.

| Team 1 start error | n | Joint mean (mm) | Share of joint error |
|---|---|---|---|
| 0–10 mm | 131 | 3.62 | 34% |
| 10–20 mm (and 30–40 mm) | 50 | ~8.3 (calculated) | ~30% |
| 20–30 mm | 18 | 17.11 | 22% |
| ≥ 40 mm | 9 | 20.85 | 14% |

Three facts follow:

- **The tail is the target.** Suppose the 29 lesions that start ≥ 20 mm off had the error of the 10–20 mm bin (~8.3 mm). Then the joint mean would decrease by about 1.2 mm, to about 5.4 mm. That is the same as Team 2 on synthetic windows (5.40 mm). This is an estimate, not a measurement.
- **The tail comes from uniGradICON failures and the gate.** uniGradICON with 50 instance-optimisation steps (T1-5b) has the best median of all methods (7.73 mm). But 13% of its val lesions are outside the 128 mm window. The gate uses it only when it agrees with `local` within τ = 25 mm. Otherwise the gate uses `local`, which has a median of 9.36 mm. So every lesion where uniGradICON fails gets a mediocre centre at best.
- **z is the weakest axis.** Team 1's val residual SDs are (7.1, 8.2, 11.7) mm. The axial direction has the largest error.

One limit: Team 2 also contributes to the tail. In the 20–30 mm bin the lesion is inside the window, but the joint error is still 17.1 mm. N1 made this bin worse (13.2 → 19.0 mm). A better window helps these lesions, but it does not explain all of their error.

## Option 1: measure the ceiling of the centres we already have

Cost: about one hour, on the cluster, with no new registration.

The script is `scripts/team1_oracle.py`. Run it with `sbatch scripts/team1_oracle.sbatch`. Set `JOINT=<predictions.csv>` to add the joint errors.

The cluster has these centres files for every lesion: `affine`, `local`, `bspline8`, `organ_shift`, `organ_affine_*`, `ugi_ioNone`, `ugi_io50`, `hybrid_ugi_local`. Do these steps:

1. For each val and train lesion, calculate the error of every candidate.
2. Calculate the "oracle" error: the minimum over the candidates.
3. Calculate two simple combinations: the coordinate-wise median and the geometric median of the candidates.
4. Split all results by the start bins of the table above.
5. Find the lesions where `ugi_io50` fails (> 25 mm). For each of them, record these values:
   - the scan z extents of BL and FU, and the overlap of the two scan ranges
   - the lesion type
   - the distance of the lesion to the scan border

How to read the result:

- If the oracle is much better than `hybrid` in the ≥ 20 mm bins, the candidates are good enough. Then the problem is selection (Option 3).
- If the oracle is also bad there, every method fails on the same lesions. Then we need new candidate sources (Options 4–6).
- If the `ugi_io50` failures have a small scan overlap or a large difference in scan range, Option 2 is the likely fix.

## Option 2: give uniGradICON pre-aligned, cropped scans

Cost: one GPU rerun of `team1_unigradicon.py` with a small change. Expected gain: probably the largest of all the options, if the failures come from the field of view (to check with Option 1).

`team1_unigradicon.py` gives uniGradICON the two raw scans. The BL and FU patient coordinates are about 1 m apart. BL and FU often cover different body ranges, for example whole body and chest. uniGradICON resamples each scan to a fixed grid (175³ in the GradICON code, check this in the installed version). So a whole-body scan gets about 5–10 mm voxels, and the network must find a large z shift that it did not see in training. That can explain the heavy tail of T1-5a and T1-5b (18% and 13% of lesions outside the window).

Change:

1. Use the existing affine transform (T1-2b) to resample FU onto the BL grid.
2. Crop both scans to the z range that both scans cover, plus a margin of about 20 mm.
3. Run uniGradICON on the cropped pair, with and without 50 instance-optimisation steps.
4. Compose the transforms: BL point → uniGradICON → affine → FU point.

A second step is a regional run. Crop a cube of about 300 mm around each group of lesions, and run uniGradICON on that cube. Then the voxels are about 1.7 mm, not 5–10 mm. This costs more GPU time, because there is one run per region, not one per scan pair.

The autoPET IV Task 2 winner also uses uniGradICON to propose the FU lesion position ([arXiv 2605.23118](https://arxiv.org/pdf/2605.23118.pdf)). LesionLocator uses a GradICON registration backbone for tracking ([arXiv 2502.20985](https://arxiv.org/html/2502.20985v1)). So the field uses the same kind of registration as Team 1 on the same kind of data. This suggests that a more reliable uniGradICON is a better investment than a completely different method.

## Option 3: replace the distance gate with a learned selector

Cost: one to two days, CPU only. It uses the centres from Option 1 and Option 2.

The current gate has one rule: use `ugi_io50` if it is within 25 mm of `local`. We chose τ on val. The gate cannot tell which of the two is right when they disagree. A selector can use more information:

- **Agreement features.** The pairwise distances between all candidates, and the distance of each candidate to the median of the others.
- **Local image similarity.** Cut a cube of about 64 mm around the BL lesion. Cut the same cube in FU around each candidate. Calculate NCC or MIND similarity at 2–4 mm. A failed registration usually gives a low local similarity.
- **Transform quality.** The Jacobian determinant of the uniGradICON field near the lesion. Folds or extreme values mark a bad field.
- **Team 2's opinion.** Run Team 2 at each candidate window. Record the peak probability and the spread of the 8 TTA predictions. The earlier tail note found that ensemble spread detects failures better than peak probability ([tail note](../research_notes/Team%202%20model%20and%20data%20improvements/tail_and_ambiguous_cases.md)).

Train a small model (for example, gradient-boosted trees) on the 2173 train lesions to predict the error of each candidate. At inference, select the candidate with the smallest predicted error. This also removes one use of val for selection (τ).

A cheaper version does not train anything. Use the geometric median of three or more candidates. A median ignores one bad candidate when the others agree.

### Multi-hypothesis windows

A related change moves the selection into Team 2. Cut a window at each of the K best candidates (K = 2 or 3). Run Team 2 on each window. Select the prediction with the best confidence (TTA spread, or the agreement between windows). If two windows give the same FU point, that point is probably correct. The `--two-pass` readout in `evaluate_joint.py` already cuts a second window. This change adds windows at other candidates, not only at the first estimate.

## Option 4: anatomical embeddings as an independent candidate

Cost: several days. It needs a GPU and external code.

SAM (Self-supervised Anatomical eMbedding) learns one feature vector for each voxel without labels. To find the FU point, compare the embedding of the BL lesion point with every FU voxel. The FU point is the nearest neighbour ([Yan et al., arXiv 2012.02383](https://arxiv.org/pdf/2012.02383)). The search covers the whole scan. So there is no capture range, and the method does not depend on a good start. The authors report 91% accuracy for follow-up lesion matching on DeepLesion CT. Supervised methods got 82%. The newer UAE / SAMv2 adds a semantic embedding and a more stable matching step ([arXiv 2311.15111](https://arxiv.org/html/2311.15111v3)). The code is public (alibaba-damo-academy on GitHub).

Why it fits our problem:

- It fails for different reasons than intensity registration. That makes it a useful third vote for the selector in Option 3.
- The embedding describes the anatomy around the point, not the lesion itself. So lesion growth has less effect on it than on Team 2's template.
- Deep Lesion Tracker (our reference) uses a similar idea: an anatomy signal that guides the search ([Cai et al., CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Cai_Deep_Lesion_Tracker_Monitoring_Lesions_in_4D_Longitudinal_Imaging_Studies_CVPR_2021_paper.pdf)).

Risk: the public weights come from DeepLesion (chest and abdomen). Our scans are whole body (melanoma). Check the accuracy on train before use.

SAME++ uses the same embeddings for full registration (affine, coarse, deformable, instance optimisation) ([arXiv 2311.14986](https://arxiv.org/pdf/2311.14986)). It is a larger change than a point match.

## Option 5: ConvexAdam as a second registration family

Cost: two to three days. It needs a GPU, and it needs no training.

ConvexAdam does a discrete search over displacements, then an Adam-based instance optimisation ([Siebert et al., arXiv 2112.03053](https://arxiv.org/pdf/2112.03053)). The discrete search finds large displacements that gradient methods miss. The authors used a capture range of 64 mm per axis. ConvexAdam ranked first overall in Learn2Reg 2021 and won Abdomen CT-CT. It works with MIND features, which need no training.

Use it in a 160–200 mm cube around each lesion, after the affine step. This is the deformable version of our `local` method. Feature variants with pretrained features exist: SAMConvex ([arXiv 2307.09727](https://arxiv.org/pdf/2307.09727)) and DINO-Reg, which won OncoReg with DINOv2 features ([arXiv 2402.15687](https://arxiv.org/pdf/2402.15687)).

TotalRegistrator is a whole-body CT model trained on 695 longitudinal CT pairs ([arXiv 2508.04450](https://arxiv.org/html/2508.04450v1)). Its data is close to ours. We did not find out if its weights are public. Check this before you plan work on it.

## Option 6: smaller, cheap changes

- **Bone landmarks for z.** TotalSegmentator masks are already on the cluster. Vertebrae are rigid, and the vertebral level gives z directly. Fit the z shift from the 2–4 vertebrae nearest to the lesion. Use it as a candidate or as a z-only correction. `organ_shift` uses the host organ, which moves with breathing. Vertebrae do not.
- **Lesion-centred instance optimisation.** Run the uniGradICON instance optimisation with the similarity only inside a cube around the lesion. This is the same idea as `local_rigid`, but deformable.
- **Choose τ on train.** The `team1_combine.py` docstring says "chosen on train", but the README says τ was chosen on val. Fix this before the test run, whatever else changes.

## Option 7: larger changes that also touch Team 2

These options change the task split. Plan them only if Options 1–5 do not remove the tail.

- **Lesion detection and matching.** Segment the FU lesions, use each connected component as a candidate, and select one with the registration prior, appearance and volume. Published pipelines use registration followed by assignment or bipartite matching ([arXiv 2404.16544](https://arxiv.org/pdf/2404.16544)). This turns a far-off guess into a discrete choice. It also helps grown lesions, because the centre of a segmented mass is easy to calculate. Risk: a missed detection gives no candidate. A segmenter can train on the train-split FU masks, or LesionLocator can run zero-shot.
- **LesionLocator end to end.** It is public ([GitHub](https://github.com/MIC-DKFZ/LesionLocator)), zero-shot, and it takes the BL mask as a prompt. The centroid of its FU mask is a full prediction. Run it as an outside baseline (already in the plan in [Teams](../docs/wiki/Teams.md)) and as one more candidate.
- **Coarse-to-fine Team 2.** Add a first Team 2 stage with a larger field of view (for example 256 mm at 4 mm). It finds the region, and the current model refines it. Deep Lesion Tracker uses a similar two-step design. This moves part of the window problem into a trained model. N1 shows that training on wide offsets already helps the ≥ 40 mm bin (52.6 → 21.3 mm).

## Recommended order

| Step | Option | Cost | Needs |
|---|---|---|---|
| 1 | Oracle and failure check of existing centres | ~1 h | cluster, existing files |
| 2 | Pre-aligned, cropped uniGradICON | ~1 day | GPU |
| 3 | Geometric median, then learned selector | 1–2 days | CPU |
| 4 | Multi-hypothesis windows into Team 2 | ~1 day | existing Team 2 model |
| 5 | SAM / UAE point match as a candidate | several days | GPU, external code |
| 6 | ConvexAdam + MIND in a lesion cube | 2–3 days | GPU |
| 7 | Detection and matching, or coarse-to-fine Team 2 | 1–2 weeks | training |

Step 1 decides the direction of the rest. Do step 1 first.

## Limits

- We did not inspect the per-lesion results. They are on the cluster (`experiments/02*/runs/*/joint/predictions.csv` and `$T1/centres/`). The causes of the uniGradICON failures in Option 2 are a hypothesis until Option 1 checks them.
- The share of error per bin uses bin means from the log. We calculated the 10–20 mm value. The log does not give it.
- Val has 208 lesions from 28 patients, and one patient has about a quarter of them. The ≥ 20 mm bins have 29 lesions. A change of 1 mm in the mean needs a paired bootstrap before we trust it.
- We did not test the literature methods (Options 4–7) on our data. Their reported numbers come from other datasets.
