"""Option 4 of reports/Window placement alternatives.md: anatomical-embedding point match with the official SAM / UAE
code (Yan et al., arXiv 2012.02383; Bai et al., arXiv 2311.15111; github.com/alibaba-damo-academy/
self-supervised-anatomical-embedding-v2, MIT licence), pretrained UAE-S weights SAMv2_iter_20000.pth, no training.

Usage: PYTHONPATH=src python scripts/team1_sam.py RAW TEAM1_DIR OUT --sam-root SAM_REPO [--splits train,val]
           [--patients P1,P2] [--shard K/N] [--check N] [--no-fp]
TEAM1_DIR is read only (lesions.csv). For each lesion the script embeds the BL and the FU scan (whole scans, official
read_image: 2 mm grid, CT window -1024..3071), takes the embeddings of the BL lesion centre and searches the whole FU
scan; there is no registration start. Two read-outs:
  sam     official UAE-S nearest neighbour (interfaces.get_sim_embed_semantic_loc): the mean of the fine (local),
          coarse (global) and semantic cosine similarity maps, upsampled to the FU scan's own grid, then the arg max.
  sam_fp  UAE structural inference (tools/demo_semantic_stable_points.fixed_point_iterations): 5x5x5 query points
          round the BL centre, two forward-backward rounds, keep the consistent pairs, robust affine fit, shift back.
Per patient it writes OUT/parts/<pid>.csv (resumable; --shard K/N does every N-th patient and stops there). A run
without --shard then writes OUT/centres/sam.csv and OUT/centres/sam_fp.csv (same format as every Team 1 centres file)
and OUT/sam_details.csv (scores, embedding mode, errors). Test split: refused.
--check N: for N patients, compare the mm <-> LPS-grid mapping of lesionloc.sam_points with read_image voxel by voxel,
and match each BL lesion centre to its own BL scan (should come back within a few mm). Writes nothing.
Needs a GPU and its own venv (Python 3.9, torch 1.9, mmcv-full 1.4.7): see scripts/team1_sam.sbatch.
"""
import argparse
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

from lesionloc.sam_points import clip_index, grid_size_lps, lps_axes, lps_index_to_mm, mm_to_lps_index, nms_peaks, \
    pad_ranks, shard_patients, to_lps_index

XYZ = ["x_mm", "y_mm", "z_mm"]
IDS = {"patient": str}
CHUNK, MARGIN = 160, 32  # z slices of the 2 mm grid per chunk when a whole scan does not fit on the GPU


def scan_path(raw, pid, tag, i):  # as lesionloc.team1.scan_path, which does not import on Python 3.9
    f = Path(raw) / "inputsTr" / f"{pid}_{tag}_img_{int(i):02d}.nii.gz"
    return f if f.exists() else Path(raw) / "targetsTr" / f.name


def header(path):
    r = sitk.ImageFileReader()
    r.SetFileName(str(path))
    r.ReadImageInformation()
    return r


class Sam:
    """The official model and matching functions. Imports torch / mmcv / the SAM repo only when built."""

    def __init__(self, root, config, checkpoint):
        root = Path(root).resolve()
        sys.path[:0] = [str(root), str(root / "tools")]
        import torch
        from mmcv import Config
        from mmcv.parallel import MMDataParallel
        from mmcv.runner import load_checkpoint
        from mmdet.models import build_detector
        import interfaces  # SAM repo tools/: imports the sam package (registers the model), matching functions
        import utils as sam_utils  # SAM repo tools/utils.py: read_image, make_local_grid_patch

        self.torch, self.interfaces, self.utils = torch, interfaces, sam_utils
        cfg = Config.fromfile(str(root / config))
        # as interfaces.init, but no torchvision resnet18 download: the checkpoint replaces every weight anyway
        cfg.model.backbone.pretrained = None
        cfg.model.backbone.pretrained2d = False
        model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
        load_checkpoint(model, str(root / checkpoint), map_location="cpu", strict=True)
        self.model = MMDataParallel(model, device_ids=[0]).eval()
        self.dev = torch.device("cuda:0")
        with torch.no_grad():  # z stride of each output head, for chunked embedding
            outs = self.model.module.extract_feat(torch.zeros(1, 1, 64, 64, 64, device=self.dev))
        self.zstride = [64 // o.shape[2] for o in outs]

    def read(self, path):
        """Official read_image: (info, batch, norm_ratio). info['shape'] = (1, Y, X, Z) of the LPS+ grid."""
        return self.utils.read_image(str(path), is_MRI=False)

    def embed(self, batch):
        """[fine, coarse, semantic] embeddings (half, on the GPU) and 'full' or 'chunked'."""
        torch = self.torch
        try:
            with torch.no_grad():
                out = self.model(return_loss=False, rescale=True, **batch)  # = interfaces.get_embedding
            return list(out[:3]), "full"
        except RuntimeError as e:  # cuDNN also refuses batch norm on very large tensors (CUDNN_STATUS_NOT_SUPPORTED)
            if "out of memory" not in str(e) and "CUDNN_STATUS_NOT_SUPPORTED" not in str(e):
                raise
        torch.cuda.empty_cache()
        return self.embed_chunked(_tensor(batch["img"], torch)), "chunked"

    def embed_chunked(self, img, chunk=CHUNK):
        """Whole-scan embedding in z chunks with MARGIN slices of context on each side. Chunk and margin are multiples
        of 4, the largest z stride of the heads, so every head's grid lines up with the whole-scan grid. Halves the
        chunk on out-of-memory (wide scans): 160, 80, 40, 20 slices."""
        torch = self.torch
        try:
            return self._chunks(img, chunk)
        except RuntimeError as e:
            if chunk <= 20 or ("out of memory" not in str(e) and "CUDNN_STATUS_NOT_SUPPORTED" not in str(e)):
                raise
        torch.cuda.empty_cache()
        return self.embed_chunked(img, chunk // 2)

    def _chunks(self, img, chunk):
        torch = self.torch
        img = img.reshape(1, 1, *img.shape[-3:])
        D = img.shape[2]
        parts = [[] for _ in self.zstride]
        with torch.no_grad():
            for s in range(0, D, chunk):
                e = min(s + chunk, D)
                ws, we = max(0, s - MARGIN), min(D, e + MARGIN)
                outs = self.model.module.extract_feat(img[:, :, ws:we].to(self.dev))
                for k, (o, st) in enumerate(zip(outs, self.zstride)):
                    a = (s - ws) // st
                    b = o.shape[2] if e == D else (e - ws) // st
                    parts[k].append(o[:, :, a:b])
                del outs
        return [torch.cat(p, dim=2) for p in parts]

    def match_nn(self, e1, e2, pt1, nr1, info2, nr2):
        """Official UAE-S nearest neighbour. pt1: (x, y, z) index in the BL LPS+ grid -> FU (x, y, z), score."""
        q = query_normed(pt1, nr1, e1[0].shape)
        shape2 = info2["shape"]
        xyz, score = self.interfaces.get_sim_embed_semantic_loc(e1, e2, q, (shape2[3], shape2[1], shape2[2]),
                                                                norm_info=nr2, write_sim=False, use_sim_coarse=True)
        return np.array(xyz, dtype=float), float(score)

    def match_fp(self, e1, e2, pt1, nr1, info2, nr2, x_margin=2, y_margin=2, z_margin=2, iterations=4, region=None):
        """tools/demo_semantic_stable_points.fixed_point_iterations of the SAM repo (MIT licence), copied because
        that module sets CUDA_VISIBLE_DEVICES and changes directory on import. Changes: no prints, the query
        point is clamped into the embedding grid, and it returns None when no pair passes the consistency check.
        region=(centre, radius): (x, y, z) index and radius in voxels of the fine FU embedding grid (4 mm). The
        BL -> FU steps then search only that sphere (--peaks: refinement started from one peak). The FU -> BL
        steps always search the whole BL scan."""
        import statsmodels.api as sm
        official = self.interfaces.get_sim_semantic_embed_loc_multi_embedding_space

        def sem(a, b, q, dev, batch=25):  # same result, 25 query points at a time: large scans ran out of memory
            out = [official(a, b, q[i:i + batch], dev) for i in range(0, len(q), batch)]
            return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
        if region is not None:
            fwd = lambda a, b, q, dev: self.sem_region(a, b, q, *region)  # noqa: E731
        else:
            fwd = sem
        pt1 = np.asarray(pt1, dtype=int)
        fine = e1[0].shape  # (1, C, Z, Y, X)
        top = np.array([fine[4], fine[3], fine[2]]) - 1
        centre = np.minimum(np.floor(pt1 * nr1 * 0.5).astype(int), top)
        q = self.utils.make_local_grid_patch(centre, x_margin, y_margin, z_margin, fine[4], fine[3], fine[2])
        top2 = np.array([e2[0].shape[4], e2[0].shape[3], e2[0].shape[2]]) - 1
        for i in range(iterations):
            if i % 2 == 0:
                if i > 0:
                    q = np.minimum(np.floor(pt * nr1 * 0.5).astype(int), top)
                k, score = fwd(e1, e2, q, self.dev)
                pt = np.round((k * 2 + 0.5) / nr2).astype(int)
                k_final = pt
            else:
                q = np.minimum(np.floor(pt * nr2 * 0.5).astype(int), top2)
                k, score = sem(e2, e1, q, self.dev)
                pt = np.round((k * 2 + 0.5) / nr1).astype(int)
                q_final, final_score = pt, score
        dis = np.linalg.norm((q_final - pt1) * nr1, axis=1)
        keep = (dis < 100) & (final_score > 0.8)
        if not keep.any():
            return None, float(final_score.mean())
        fq, fk, fs = q_final[keep], k_final[keep], final_score[keep]
        _, first = np.unique(fk, axis=0, return_index=True)  # one query per distinct key, as in the original
        first = np.sort(first)
        final_q, final_k = fq[first], fk[first]
        if len(final_q) < 5:  # too few pairs for the robust affine fit
            return None, float(final_score.mean())
        ones = np.ones((len(final_q), 1))
        q_ext = np.concatenate([final_q, ones], axis=1)
        m = []
        if len(np.unique(final_k[:, 2])) == 1:
            z_ratio = nr1[2] / nr2[2]
            z_bias = final_k[0, 2] - np.unique(final_q[:, 2])[0] * z_ratio
            for ax in (0, 1):
                m.append(sm.RLM(final_k[:, ax], np.concatenate([q_ext[:, 0:2], q_ext[:, 3:]], axis=1)).fit().params)
            m.append([0, 0, z_bias])
            m.append(np.array([0, 0, 1]))
            m = np.array(m, dtype=float)
            m = np.concatenate([m[:, :2], np.array([0, 0, z_ratio, 0]).reshape(-1, 1), m[:, 2:]], axis=1)
        else:
            for ax in (0, 1, 2):
                m.append(sm.RLM(final_k[:, ax], q_ext).fit().params)
            m.append(np.array([0, 0, 0, 1]))
            m = np.array(m, dtype=float)
        shift = final_q - pt1
        k_shift = (final_k - (m[:3, :3] @ shift.T).T).astype(int)
        s2 = info2["shape"]
        k_shift = np.clip(k_shift, 0, np.array([s2[2], s2[1], s2[3]]) - 1)
        return np.mean(k_shift, axis=0).astype(int).astype(float), float(fs.mean())

    def sem_region(self, a, b, q, centre, radius, batch=25):
        """As the official get_sim_semantic_embed_loc_multi_embedding_space (same operations and dtypes), but the
        arg max is taken only inside a sphere of the key's fine grid. centre: (x, y, z), radius: fine voxels."""
        torch, F = self.torch, self.torch.nn.functional
        fine_q, sem_q = a[0], a[2]
        coarse_q = F.normalize(F.interpolate(a[1], fine_q.shape[2:], mode="trilinear", align_corners=False), dim=1)
        fine_k, sem_k = b[0], b[2]
        coarse_k = F.normalize(F.interpolate(b[1], fine_k.shape[2:], mode="trilinear", align_corners=False), dim=1)
        Z, Y, X = fine_k.shape[2:]
        zz, yy, xx = torch.meshgrid(*(torch.arange(n, device=fine_k.device) for n in (Z, Y, X)))
        inside = ((xx - centre[0]) ** 2 + (yy - centre[1]) ** 2 + (zz - centre[2]) ** 2) <= radius ** 2
        locs, scores = [], []
        for i in range(0, len(q), batch):
            qq = q[i:i + batch]
            sims = []
            for qe, ke in ((fine_q, fine_k), (coarse_q, coarse_k), (sem_q, sem_k)):
                qv = qe[0, :, qq[:, 2], qq[:, 1], qq[:, 0]].transpose(1, 0)
                sims.append(torch.einsum("nc,ck->nk", qv, ke[0].reshape(128, -1)).view(len(qq), Z, Y, X))
            sim = (sims[0] + sims[1] + sims[2]) / 3
            sim = torch.where(inside[None], sim, torch.full_like(sim, -10.0))
            for j in range(len(qq)):
                ind = torch.where(sim[j] == sim[j].max())
                locs.append([int(ind[2][0]), int(ind[1][0]), int(ind[0][0])])
                scores.append(float(sim[j].max()))
        return np.array(locs, dtype=int), np.array(scores)

    def peaks(self, e1, e2, pt1, nr1, info2, spacing_zyx, k=5, nms_mm=20.0, pool=5000):
        """Top k separate peaks of the `sam` similarity map (official, mean of fine, coarse and semantic, on the FU
        scan's own grid). Peaks are local maxima (3x3x3), ranked by similarity, each more than nms_mm from every
        higher peak. Returns [((x, y, z) index in the FU LPS+ grid, similarity)], rank order, at most k."""
        torch = self.torch
        q = query_normed(pt1, nr1, e1[0].shape)
        s2 = info2["shape"]
        sim = self.interfaces.get_sim_embed_semantic_loc(e1, e2, q, (s2[3], s2[1], s2[2]), norm_info=nr1,
                                                         return_sim=True, use_sim_coarse=True).float()
        local = torch.nn.functional.max_pool3d(sim, 3, stride=1, padding=1) == sim
        vals = torch.where(local, sim, torch.full_like(sim, -10.0)).flatten()
        top = torch.topk(vals, min(pool, vals.numel()))
        v, i = top.values.cpu().numpy(), top.indices.cpu().numpy()
        del sim, local, vals
        v, i = v[v > -10], i[v > -10]
        zyx = np.stack(np.unravel_index(i, (s2[3], s2[1], s2[2])), 1)
        chosen = nms_peaks(zyx, v, spacing_zyx, k=k, radius_mm=nms_mm)
        return [(zyx[c][::-1].astype(float), float(v[c])) for c in chosen]


def _tensor(x, torch):
    """The image tensor inside read_image's collated batch (lists / DataContainers)."""
    while not torch.is_tensor(x):
        x = x[0] if isinstance(x, (list, tuple)) else x.data
    return x


def query_normed(pt, nr, fine_shape):
    """Query point on the 2 mm grid, kept inside the fine embedding grid (the official code floors q / 2)."""
    q = np.asarray(pt, dtype=float) * nr
    top = 2 * (np.array([fine_shape[4], fine_shape[3], fine_shape[2]]) - 1) + 1.0
    return np.clip(q, 0, top)


def lps_grid_check(info, h):
    """read_image's grid must be the LPS+ grid of lesionloc.sam_points: same size, (Y, X, Z) order."""
    g = grid_size_lps(h)
    assert tuple(info["shape"][1:]) == (g[1], g[0], g[2]), (info["shape"], g)


def check(sam, les, raw, n):
    rng = np.random.default_rng(0)
    for pid in sorted(les.patient.unique())[:n]:
        g = les[les.patient == pid]
        ib = int(g.img_id_bl.iloc[0])
        path = scan_path(raw, pid, "BL", ib)
        img = sitk.ReadImage(str(path))
        arr, h = sitk.GetArrayViewFromImage(img), img
        info, batch, nr = sam.read(path)
        lps_grid_check(info, h)
        idx = np.stack([rng.integers(0, s, 500) for s in h.GetSize()], 1)
        bad = 0
        for i in idx:
            x, y, z = to_lps_index(i, h.GetSize(), h.GetDirection()).astype(int)
            bad += int(info["img"][y, x, z] != arr[i[2], i[1], i[0]])
        emb, mode = sam.embed(batch)
        errs = []
        for r in g[g.img_id_bl == ib].itertuples():
            bl = np.array([r.bl_x, r.bl_y, r.bl_z])
            pt1 = clip_index(mm_to_lps_index(h, bl), grid_size_lps(h))
            xyz, score = sam.match_nn(emb, emb, pt1, nr, info, nr)
            errs.append(np.linalg.norm(lps_index_to_mm(h, xyz) - bl))
        print(f"{pid} BL{ib:02d} size {h.GetSize()} dir {np.round(h.GetDirection(), 2).tolist()} "
              f"voxel mismatches {bad}/500, self-match error mm {np.round(errs, 2).tolist()} ({mode})", flush=True)
        # --peaks: rank 1 must be the `sam` read-out, and sem_region with an unlimited sphere must be the official
        r0 = g[g.img_id_bl == ib].iloc[0]
        pt1 = clip_index(mm_to_lps_index(h, [r0.bl_x, r0.bl_y, r0.bl_z]), grid_size_lps(h))
        xyz, _ = sam.match_nn(emb, emb, pt1, nr, info, nr)
        sp = np.asarray(h.GetSpacing())[lps_axes(h.GetDirection())[0]][::-1]
        pk = sam.peaks(emb, emb, pt1, nr, info, sp, k=5)
        fine = emb[0].shape
        q = sam.utils.make_local_grid_patch(np.floor(pt1 * nr * 0.5).astype(int), 2, 2, 2, fine[4], fine[3], fine[2])
        l_off, s_off = sam.interfaces.get_sim_semantic_embed_loc_multi_embedding_space(emb, emb, q, sam.dev)
        l_reg, s_reg = sam.sem_region(emb, emb, q, np.zeros(3), 1e6)
        print(f"  peaks: rank 1 {pk[0][0].tolist()} vs sam {xyz.tolist()}, {len(pk)} peaks, scores "
              f"{[round(p[1], 3) for p in pk]}; sem_region = official: {np.array_equal(l_off, l_reg)}, "
              f"max score diff {np.abs(s_off - s_reg).max():.4f}", flush=True)
        # the out-of-memory fallback must give (nearly) the same embeddings as the whole scan
        chunked = sam.embed_chunked(_tensor(batch["img"], sam.torch))
        cos = [float((a.float() * b.float()).sum(1).mean()) if a.shape == b.shape else float("nan")
                for a, b in zip(emb, chunked)]
        print(f"  chunked vs whole scan: shapes {[tuple(c.shape) for c in chunked]} vs {[tuple(e.shape) for e in emb]},"
              f" mean cosine per head {np.round(cos, 4).tolist()}", flush=True)
        del emb, chunked
        sam.torch.cuda.empty_cache()


def run_patient(sam, les, raw, pid, do_fp, peaks=0, nms_mm=20.0):
    g = les[les.patient == pid]
    cache = OrderedDict()

    def get(tag, i):
        key = (tag, int(i))
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        while len(cache) >= 2:  # a whole-body scan's embeddings take up to ~3 GB of GPU memory
            cache.popitem(last=False)
            sam.torch.cuda.empty_cache()
        path = scan_path(raw, pid, tag, i)
        t = time.time()
        info, batch, nr = sam.read(path)
        h = header(path)
        lps_grid_check(info, h)
        t1 = time.time()
        emb, mode = sam.embed(batch)
        del batch
        print(f"  {path.name}: read {t1 - t:.0f} s, embed {time.time() - t1:.0f} s ({mode})", flush=True)
        info = {"shape": info["shape"]}  # drop the image arrays
        cache[key] = (info, nr, emb, h, mode)
        return cache[key]

    rows = []
    for (ib, ifu), gg in g.groupby(["img_id_bl", "img_id_fu"]):
        b_info, b_nr, b_emb, b_h, b_mode = get("BL", ib)
        f_info, f_nr, f_emb, f_h, f_mode = get("FU", ifu)
        if peaks:
            for r in gg.itertuples():
                rows += peak_rows(sam, r, pid, (b_nr, b_emb, b_h), (f_info, f_nr, f_emb, f_h), do_fp, peaks, nms_mm,
                                  f"{b_mode}/{f_mode}")
            continue
        for r in gg.itertuples():
            row = dict(patient=pid, lesion=r.lesion, mode=f"{b_mode}/{f_mode}")
            try:
                pt1 = clip_index(mm_to_lps_index(b_h, [r.bl_x, r.bl_y, r.bl_z]), grid_size_lps(b_h))
                xyz, row["score_nn"] = sam.match_nn(b_emb, f_emb, pt1, b_nr, f_info, f_nr)
                row.update(zip(["nn_x", "nn_y", "nn_z"], lps_index_to_mm(f_h, xyz)))
                if do_fp:
                    xyz, row["score_fp"] = sam.match_fp(b_emb, f_emb, pt1, b_nr, f_info, f_nr)
                    row["fp_ok"] = xyz is not None
                    if xyz is not None:
                        row.update(zip(["fp_x", "fp_y", "fp_z"], lps_index_to_mm(f_h, xyz)))
            except Exception:  # one bad lesion must not lose the patient
                row["error"] = traceback.format_exc(limit=2)[-500:]
                print(pid, r.lesion, "FAILED", row["error"], flush=True)
            rows.append(row)
    return pd.DataFrame(rows)


def peak_rows(sam, r, pid, bl, fu, do_fp, k, nms_mm, mode):
    """--peaks: k rows for one lesion (rank 1..k). Raw peak of the `sam` map, and (do_fp) the fixed-point read-out
    with the BL -> FU search limited to a sphere of nms_mm around that peak. Fewer than k peaks: rank 1 repeats."""
    b_nr, b_emb, b_h = bl
    f_info, f_nr, f_emb, f_h = fu
    try:
        pt1 = clip_index(mm_to_lps_index(b_h, [r.bl_x, r.bl_y, r.bl_z]), grid_size_lps(b_h))
        spacing_zyx = np.asarray(f_h.GetSpacing())[lps_axes(f_h.GetDirection())[0]][::-1]
        found = sam.peaks(b_emb, f_emb, pt1, b_nr, f_info, spacing_zyx, k=k, nms_mm=nms_mm)
        n_found = len(found)
        top2 = np.array([f_emb[0].shape[4], f_emb[0].shape[3], f_emb[0].shape[2]]) - 1
        rows = []
        for rank, (xyz, score) in enumerate(pad_ranks(found, k), start=1):
            row = dict(patient=pid, lesion=r.lesion, rank=rank, n_peaks=n_found, mode=mode, score=score)
            row.update(zip(XYZ, lps_index_to_mm(f_h, xyz)))
            if do_fp:
                centre = np.minimum(np.floor(xyz * f_nr * 0.5).astype(int), top2)
                fxyz, row["fp_score"] = sam.match_fp(b_emb, f_emb, pt1, b_nr, f_info, f_nr,
                                                     region=(centre, nms_mm / 4.0))  # fine grid: 4 mm voxels
                row["fp_ok"] = fxyz is not None
                if fxyz is not None:
                    row.update(zip(["fp_x_mm", "fp_y_mm", "fp_z_mm"], lps_index_to_mm(f_h, fxyz)))
            rows.append(row)
        return rows
    except Exception:  # one bad lesion must not lose the patient
        err = traceback.format_exc(limit=2)[-500:]
        print(pid, r.lesion, "FAILED", err, flush=True)
        return [dict(patient=pid, lesion=r.lesion, rank=1, error=err)]


def collect_peaks(les, out, k):
    """--peaks: OUT/sam_peaks.csv (all ranks) and OUT/centres/sam_peak<r>.csv, one per rank, in the Team 1 centres
    format. A centres file uses the refined point (fp_*) where it exists, else the raw peak (column `source`)."""
    d = pd.concat([pd.read_csv(p, dtype=IDS) for p in sorted((out / "parts").glob("*.csv"))])
    d = les[["patient", "lesion"]].merge(d, on=["patient", "lesion"], how="inner")
    fp = ["fp_x_mm", "fp_y_mm", "fp_z_mm"]
    has_fp = d.reindex(columns=fp).notna().all(axis=1)
    d["source"] = np.where(has_fp, "fp", "peak")
    d.to_csv(out / "sam_peaks.csv", index=False, float_format="%.3f")
    (out / "centres").mkdir(parents=True, exist_ok=True)
    for rank in range(1, k + 1):
        g = d[d["rank"] == rank]
        pts = np.where(has_fp[g.index].to_numpy()[:, None], g.reindex(columns=fp).to_numpy(float),
                       g[XYZ].to_numpy(float))
        ok = np.isfinite(pts).all(1)
        res = g.loc[ok, ["patient", "lesion"]].reset_index(drop=True)
        res[XYZ] = pts[ok]
        res.to_csv(out / "centres" / f"sam_peak{rank}.csv", index=False, float_format="%.3f")
        print(f"rank {rank}: {ok.sum()} of {len(les)} lesions, {(g.source == 'fp').sum()} refined", flush=True)
    print("wrote", out / "sam_peaks.csv", out / "centres")


def collect(les, out):
    parts = [pd.read_csv(p, dtype=IDS) for p in sorted((out / "parts").glob("*.csv"))]
    d = les[["patient", "lesion", "split", "fu_x", "fu_y", "fu_z"]].merge(pd.concat(parts), on=["patient", "lesion"],
                                                                           how="left")
    true = d[["fu_x", "fu_y", "fu_z"]].to_numpy(float)
    (out / "centres").mkdir(parents=True, exist_ok=True)
    for name, c in (("sam", ["nn_x", "nn_y", "nn_z"]), ("sam_fp", ["fp_x", "fp_y", "fp_z"])):
        if c[0] not in d:
            continue
        pts = d[c].to_numpy(float)
        ok = np.isfinite(pts).all(1)
        # same layout and number format as lesionloc.team1.write_centres
        res = d.loc[ok, ["patient", "lesion"]].reset_index(drop=True)
        res[XYZ] = pts[ok]
        res.to_csv(out / "centres" / f"{name}.csv", index=False, float_format="%.3f")
        d[f"err_{name}"] = np.linalg.norm(pts - true, axis=1)
        for s, gs in d.groupby("split"):
            e = gs[f"err_{name}"]
            print(f"{name} {s}: {e.notna().sum()}/{len(e)} lesions, mean {e.mean():.2f} mm, median {e.median():.2f} mm,"
                  f" <= 10 mm {100 * (e <= 10).mean():.1f}%")
    d.drop(columns=["fu_x", "fu_y", "fu_z"]).to_csv(out / "sam_details.csv", index=False, float_format="%.3f")
    print("wrote", out / "centres", out / "sam_details.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("team1", help="TEAM1_DIR with lesions.csv (read only)")
    ap.add_argument("out", help="output dir: parts/, centres/sam.csv, centres/sam_fp.csv, sam_details.csv")
    ap.add_argument("--sam-root", required=True, help="clone of self-supervised-anatomical-embedding-v2")
    ap.add_argument("--config", default="configs/samv2/samv2_NIHLN.py", help="relative to --sam-root")
    ap.add_argument("--checkpoint", default="checkpoints/SAMv2_iter_20000.pth", help="relative to --sam-root")
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--patients", default="", help="comma-separated subset, for a quick check")
    ap.add_argument("--shard", default="", help="K/N: every N-th patient from K, no centres file")
    ap.add_argument("--check", type=int, default=0, help="mapping and self-match check on N patients, then stop")
    ap.add_argument("--no-fp", action="store_true", help="skip the fixed-point read-out (sam_fp)")
    ap.add_argument("--collect-only", action="store_true", help="only merge OUT/parts into the centres files")
    ap.add_argument("--peaks", type=int, default=0,
                    help="K > 0: top K separate peaks of the sam map per lesion (+ refinement unless --no-fp) "
                         "into OUT/sam_peaks.csv and OUT/centres/sam_peak1..K.csv; use a separate OUT")
    ap.add_argument("--nms-mm", type=float, default=20.0, help="--peaks: peaks are more than this apart (mm)")
    a = ap.parse_args()
    splits = a.splits.split(",")
    assert "test" not in splits, "SAM centres are for train and val only"
    out = Path(a.out)

    les = pd.read_csv(Path(a.team1) / "lesions.csv", dtype=IDS)
    les = les[les.split.isin(splits)].reset_index(drop=True)
    if a.patients:
        les = les[les.patient.isin(a.patients.split(","))].reset_index(drop=True)
    assert not (a.peaks and (out / "centres" / "sam.csv").exists()), "--peaks needs its own OUT (not the sam one)"
    done = (lambda: collect_peaks(les, out, a.peaks)) if a.peaks else (lambda: collect(les, out))
    if a.collect_only:
        return done()

    sam = Sam(a.sam_root, a.config, a.checkpoint)
    print("model ok, z strides of the heads:", sam.zstride, flush=True)
    if a.check:
        return check(sam, les, a.raw, a.check)

    (out / "parts").mkdir(parents=True, exist_ok=True)
    todo = shard_patients(les.patient, a.shard)
    for n, pid in enumerate(todo):
        part = out / "parts" / f"{pid}.csv"
        if part.exists():
            continue
        t = time.time()
        print(f"[{n + 1}/{len(todo)}] {pid}", flush=True)
        df = run_patient(sam, les, a.raw, pid, not a.no_fp, a.peaks, a.nms_mm)
        tmp = part.with_suffix(".tmp")  # renamed only when complete: a job killed by its time limit leaves no half
        df.to_csv(tmp, index=False, float_format="%.3f")
        tmp.replace(part)
        print(f"  {len(df)} lesions in {time.time() - t:.0f} s", flush=True)
    if a.shard:
        return
    done()


if __name__ == "__main__":
    main()
