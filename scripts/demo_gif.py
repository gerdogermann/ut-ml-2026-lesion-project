"""Animated GIF of the Team 2 locator on one lesion pair, for slides.

Usage (from repo root, on the cluster):
  PYTHONPATH=src python scripts/demo_gif.py --ckpt runs/3472221/best.pt \
      --npz /gpfs/helios/projects/ml_project_lesion_tracking/data/Longitudinal-CT-processed-team2/lesions/577ef1154f_9.npz \
      --out demo.gif
The npz must be Team 2 data (bl, fu, bl_mask, fu_mask, target_mm). Its FU window is the stored, simulated Team 1 offset.
Story: scroll the FU patch, show the window centre, fade in the heatmap, draw the predicted offset, reveal the truth.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from lesionloc.model import soft_argmax
from lesionloc.prediction import flip_preds, load_siamese

EXT = (-64, 64, 64, -64)  # mm from patch centre; rows = +y (posterior) downwards, radiological view
LO, HI = (-160 + 1000) / 1400, (240 + 1000) / 1400  # soft-tissue window W400 L40 in the stored [0, 1] scale
BG, PURPLE, GREEN, RED, GOLD = "#111111", "#8b7cf6", "#22c55e", "#ef4444", "#facc15"


def predict(model, d):
    x = np.stack([d["bl"], d["fu"], d["bl_mask"], np.zeros_like(d["bl"])]).astype(np.float32)
    x = torch.from_numpy(x[None])
    with torch.inference_mode():
        _, logits = model(x)
        delta = flip_preds(model, x, lambda lg: soft_argmax(lg, model.coords))[:, 0].mean(0)  # flip TTA, as reported
        prob = logits.float().flatten(1).softmax(1).view(logits.shape)[0]
    return delta.numpy(), prob.amax(0).numpy()  # (x,y,z) mm; heatmap max over z, (y, x)


def render(d, delta, heat, out, n_scroll=14):
    t = d["target_mm"].astype(float)
    z_bl = int(d["bl_mask"].sum((1, 2)).argmax())
    z_fu = int(np.clip(round(31.5 + t[2] / 2), 0, 63))
    err = float(np.linalg.norm(delta - t))

    fig, axes = plt.subplots(1, 2, figsize=(8, 4.4), dpi=90, facecolor=BG)
    fig.subplots_adjust(0.01, 0.1, 0.99, 0.88, wspace=0.03)
    frames = []

    def frame(fu_z, centre=False, heat_a=0.0, arrow=0.0, truth=False, caption="", ms=90):
        for ax in axes:
            ax.clear()
            ax.set_axis_off()
        a, b = axes
        a.imshow(d["bl"][z_bl].astype(float), cmap="gray", vmin=LO, vmax=HI, extent=EXT, interpolation="bilinear")
        a.contour(d["bl_mask"][z_bl], [0.5], colors=RED, linewidths=2, extent=(-64, 64, -64, 64), origin="lower")  # row 0 at y=-64
        a.set_title("Baseline: lesion known", color="white", fontsize=13)
        b.imshow(d["fu"][fu_z].astype(float), cmap="gray", vmin=LO, vmax=HI, extent=EXT, interpolation="bilinear")
        b.set_title("Follow-up: where is it now?", color="white", fontsize=13)
        if heat_a:
            b.imshow(heat, cmap="hot", alpha=heat_a * (heat / heat.max()) ** 1.5, extent=EXT,  # peak only, no haze
                     interpolation="bilinear")
        if centre:
            b.plot(0, 0, "+", color=PURPLE, ms=18, mew=3)
        if arrow:
            b.annotate("", (delta[0] * arrow, delta[1] * arrow), (0, 0),
                       arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=3, mutation_scale=18))
        if arrow == 1:
            b.plot(delta[0], delta[1], "o", color=GREEN, ms=8)
        if truth:
            b.contour(d["fu_mask"][fu_z], [0.5], colors=GOLD, linewidths=2, linestyles="--",
                      extent=(-64, 64, -64, 64), origin="lower")  # row 0 at y=-64
        b.set_xlim(-64, 64)
        b.set_ylim(64, -64)
        fig.texts.clear()
        fig.text(0.5, 0.03, caption, color="white", ha="center", fontsize=12)
        fig.canvas.draw()
        frames.append((Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]), ms))

    for z in np.linspace(max(z_fu - n_scroll, 0), z_fu, n_scroll).round().astype(int):
        frame(z, caption="Two CT scans of the same patient, months apart")
    frame(z_fu, caption="Two CT scans of the same patient, months apart", ms=900)
    frame(z_fu, centre=True, caption="+ registration places a 128 mm window (Team 1)", ms=1600)
    for a_ in np.linspace(0.15, 0.75, 6):
        frame(z_fu, centre=True, heat_a=a_, caption="Siamese network compares BL lesion with every FU spot")
    frame(z_fu, centre=True, heat_a=0.75, caption="Siamese network compares BL lesion with every FU spot", ms=1400)
    for s in np.linspace(0.15, 1, 7):
        frame(z_fu, centre=True, heat_a=0.4, arrow=s, caption="Predicted offset from the window centre (Team 2)")
    frame(z_fu, centre=True, heat_a=0.4, arrow=1, caption="Predicted offset from the window centre (Team 2)", ms=1200)
    frame(z_fu, centre=True, heat_a=0.4, arrow=1, truth=True,
          caption=f"Dashed = true follow-up lesion.  Error {err:.1f} mm", ms=3500)
    plt.close(fig)

    imgs, ms = zip(*frames)
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=list(ms), loop=0, optimize=True)
    return err, len(imgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="best.pt with args.json beside it")
    ap.add_argument("--npz", required=True, help="Team 2 lesion npz (needs bl_mask, fu_mask)")
    ap.add_argument("--out", default="demo.gif")
    a = ap.parse_args()
    d = dict(np.load(a.npz))
    delta, heat = predict(load_siamese(a.ckpt), d)
    err, n = render(d, delta, heat, a.out)
    print(f"{a.out}: {n} frames, prediction {np.round(delta, 2)} mm, truth {np.round(d['target_mm'], 2)} mm, "
          f"error {err:.2f} mm")


if __name__ == "__main__":
    main()
