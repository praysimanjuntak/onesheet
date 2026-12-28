"""picture.py HOME BENCH OUT.png [--start m6] [--seed 0]: the same papyrus read by two readers that differ only in their training labels, as published and as corrected by Giovanni Pellerano.
Trains the two readers of real_labels.py again and reads the tile of the test scrolls with the most labelled ink. Each reader's ink: as many pixels as the labels call ink there."""
import argparse, sys
from pathlib import Path
import numpy as np, torch
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent / "misplaced-labels")]; import misplaced as m, real_labels as r
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import binary_erosion; from scipy.signal import fftconvolve
c = argparse.ArgumentParser(); c.add_argument("home", type=Path); c.add_argument("bench", type=Path); c.add_argument("out", type=Path); c.add_argument("--start", default="m6"); c.add_argument("--seed", type=int, default=0); c.add_argument("--device", default="cuda"); a = c.parse_args()
torch.set_num_threads(4); test = m.load(a.bench, list(m.WINDOWS))
ink, name, y, x = max(((test[n][1][y:y + m.TILE, x:x + m.TILE] == 2).sum(), n, y, x) for n in test for y, x in m.tiles(*test[n])); ct, label = test[name]; print("tile", name, y, x, "labelled ink", ink)
M = 48; y0, x0 = (int(np.clip(v - M, 0, n - m.TILE - 2 * M)) for v, n in zip((y, x), label.shape)); size = m.TILE + 2 * M; block = np.array(ct[m.LAYERS, y0:y0 + size, x0:x0 + size]); maps = {}
for labels in ("corrected", "published"):
    net = m.reader(a.home, a.start).to(a.device); r.train(net, a.home, a.start, labels, a.seed, a.device, r.STEPS, r.RATE)
    with torch.inference_mode(): maps[labels] = m.draw(net, [block], a.start, a.device).cpu().numpy()[0]
    print(labels, "read", flush=True); del net
at = {k: np.quantile(v[M:-M, M:-M], 1 - ink / m.TILE ** 2) for k, v in maps.items()}; np.savez(a.out.with_suffix(".npz"), ct=block[8], label=label[y0:y0 + size, x0:x0 + size], **maps)
fig, ax = plt.subplots(1, 2, figsize=(11, 5.7)); v = block[8].astype(float); lo, hi = np.percentile(v, (1, 99))
edge = maps["corrected"][M:-M, M:-M] > at["corrected"]; edge = edge ^ binary_erosion(edge, border_value=1); hit = fftconvolve(edge.astype(float), np.ones((150, 150)), mode="valid"); zy, zx = np.unravel_index(hit.argmax(), hit.shape)
for p, (top, left, n) in zip(ax, ((M, M, m.TILE), (M + zy, M + zx, 150))):
    p.imshow(v[top:top + n, left:left + n], cmap="gray", vmin=lo, vmax=hi, extent=(0, n, n, 0), interpolation="bicubic")
    for k, colour in (("corrected", "#4cc9f0"), ("published", "#ff8c42")): p.contour(np.arange(n) + .5, np.arange(n) + .5, maps[k][top:top + n, left:left + n], levels=[at[k]], colors=[colour], linewidths=2, linestyles="solid")
    p.set_xticks([]); p.set_yticks([])
ax[0].add_patch(plt.Rectangle((zx, zy), 150, 150, fill=False, ec="white", lw=1.2, ls="--")); ax[0].set_title(f"PHerc{m.WINDOWS[name]}, {name}, {m.TILE} x {m.TILE} pixels", fontsize=11); ax[1].set_title("The dashed square, larger", fontsize=11)
fig.legend(handles=[plt.Line2D([], [], color="#4cc9f0", lw=2.5, label="reader trained with the corrected labels"), plt.Line2D([], [], color="#ff8c42", lw=2.5, label="the same reader, trained with the labels as published")], loc="lower center", ncol=2, frameon=False, fontsize=11)
fig.tight_layout(rect=(0, .055, 1, .985)); fig.savefig(a.out, dpi=130); print("written", a.out)
