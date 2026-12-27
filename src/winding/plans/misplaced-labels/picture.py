"""picture.py HOME BENCH OUT.png [--fold B] [--seed 0] [--device cuda] [--steps 400]: the same papyrus read by two readers that differ only in the place of their training labels.
Trains arm 0 and arm 100 of misplaced.py again and reads the tile of the test scrolls with the most labelled ink. Each reader's ink: as many pixels as the labels call ink there."""
import argparse, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent)); import misplaced as m
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
c = argparse.ArgumentParser(); c.add_argument("home", type=Path); c.add_argument("bench", type=Path); c.add_argument("out", type=Path); c.add_argument("--fold", default="B"); c.add_argument("--seed", type=int, default=0); c.add_argument("--device", default="cuda"); c.add_argument("--steps", type=int, default=m.STEPS); a = c.parse_args()
torch.set_num_threads(4); seen = [n for n, s in m.WINDOWS.items() if s in m.FOLDS[a.fold]]; test = m.load(a.bench, [n for n in m.WINDOWS if n not in seen])
ink, name, y, x = max(((test[n][1][y:y + m.TILE, x:x + m.TILE] == 2).sum(), n, y, x) for n in test for y, x in m.tiles(*test[n])); ct, label = test[name]; print("tile", name, y, x, "labelled ink", ink)
M = 48; y0, x0 = (int(np.clip(v - M, 0, n - m.TILE - 2 * M)) for v, n in zip((y, x), label.shape)); size = m.TILE + 2 * M; block = np.array(ct[m.LAYERS, y0:y0 + size, x0:x0 + size]); maps = {}
for arm in ("0", "100"):
    net = m.reader(a.home, "m6").to(a.device); m.train(net, m.load(a.bench, seen), arm, a.seed, a.device, a.steps, m.RATE)
    with torch.inference_mode(): maps[arm] = m.draw(net, [block], "m6", a.device).cpu().numpy()[0]
    print(arm, "read", flush=True); del net
at = {k: np.quantile(v[M:-M, M:-M], 1 - ink / m.TILE ** 2) for k, v in maps.items()}; np.savez(a.out.with_suffix(".npz"), ct=block[8], label=label[y0:y0 + size, x0:x0 + size], **{f"arm{k}": v for k, v in maps.items()})
fig, ax = plt.subplots(1, 2, figsize=(11, 5.7)); v = block[8].astype(float); lo, hi = np.percentile(v, (1, 99))
z = np.ones((150, 150)); from scipy.ndimage import binary_erosion; from scipy.signal import fftconvolve; edge = maps["0"][M:-M, M:-M] > at["0"]; edge = edge ^ binary_erosion(edge, border_value=1); hit = fftconvolve(edge.astype(float), z, mode="valid"); zy, zx = np.unravel_index(hit.argmax(), hit.shape)
for p, (top, left, n) in zip(ax, ((M, M, m.TILE), (M + zy, M + zx, 150))):
    p.imshow(v[top:top + n, left:left + n], cmap="gray", vmin=lo, vmax=hi, extent=(0, n, n, 0), interpolation="bicubic")
    for k, colour in (("0", "#4cc9f0"), ("100", "#ff8c42")): p.contour(np.arange(n) + .5, np.arange(n) + .5, maps[k][top:top + n, left:left + n], levels=[at[k]], colors=[colour], linewidths=2, linestyles="solid")
    p.set_xticks([]); p.set_yticks([])
ax[0].add_patch(plt.Rectangle((zx, zy), 150, 150, fill=False, ec="white", lw=1.2, ls="--")); ax[0].set_title(f"PHerc{m.WINDOWS[name]}, {name}, {m.TILE} x {m.TILE} pixels", fontsize=11); ax[1].set_title("The dashed square, larger", fontsize=11)
fig.legend(handles=[plt.Line2D([], [], color="#4cc9f0", lw=2.5, label="reader trained with the labels as published"), plt.Line2D([], [], color="#ff8c42", lw=2.5, label="the same reader, all labels moved 7 pixels down and right")], loc="lower center", ncol=2, frameon=False, fontsize=11)
fig.tight_layout(rect=(0, .055, 1, .985)); fig.savefig(a.out, dpi=130); print("written", a.out)
