"""Where do the labels of the eight Bench windows lie, compared with the ink a released reader draws? label_place.py HOME BENCH OUT.json [cuda|cpu]
For every window: the shift (down, right) of the reader's map at which ink and blank labels are told apart best, whole window and four quarters.
And the blank papyrus called ink where 80% of the ink is found: with the labels as they are, moved to where M6 draws the ink, and moved to the
place that suits the reader itself best."""
import json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent)); import misplaced as m
from scipy.fft import irfft2, rfft2

home, bench, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); device = sys.argv[4] if len(sys.argv) > 4 else "cuda"; R = 16; rows = []


def full_map(net, ct, label, start):
    total, weight = np.zeros(label.shape, "f4"), np.zeros(label.shape, "f4"); T = m.TILE; hann = np.outer(*2 * [np.hanning(T + 2)[1:-1]]).astype("f4") + 1e-4
    ends = [sorted({*range(0, n - T, T // 2), n - T}) for n in label.shape]; views = [np.s_[y:y + T, x:x + T] for y in ends[0] for x in ends[1]]; views = [v for v in views if (label[v] > 0).any()]
    with torch.inference_mode():
        for i in range(0, len(views), 4):
            for v, a in zip(views[i:i + 4], m.draw(net, [np.array(ct[(m.LAYERS, *v)]) for v in views[i:i + 4]], start, device).cpu().numpy()): total[v] += a * hann; weight[v] += hann
    return 1 / (1 + np.exp(-np.clip(total / np.maximum(weight, 1e-6), -30, 30))), weight > 0


def best(p, seen, label):
    """the shift s for which p moved back by s fits the labels best: r = correlation of p with ink/blank over the labelled pixels"""
    pad = lambda a: np.pad(a.astype("f8"), ((R, R), (R, R))); shape = [n + 2 * R for n in p.shape]; F = lambda a: rfft2(pad(a), shape); ink, blank = label == 2, label == 1
    P, P2, Fi, Fb = F(p * seen), F(p * p * seen), F(ink), F(blank); c = lambda A, B: np.roll(irfft2(A * np.conj(B), shape), (R, R), (0, 1))[:2 * R + 1, :2 * R + 1]
    ni, nb = ink.sum(), blank.sum(); si, sb, s2 = c(P, Fi), c(P, Fb), c(P2, Fi) + c(P2, Fb); n = ni + nb; mean = (si + sb) / n
    r = (si / ni - sb / nb) * np.sqrt(ni * nb) / n / np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12)); y, x = np.unravel_index(r.argmax(), r.shape)

    def fine(line, i):
        if i in (0, 2 * R): return float(i - R)
        a, b, d = line[i - 1:i + 2]; return i - R + .5 * (a - d) / (a - 2 * b + d)

    return round(float(fine(r[:, x], y)), 2), round(float(fine(r[y], x)), 2), round(float(r[y, x]), 4), round(float(r[R, R]), 4)


def blank(p, seen, label, down, right):
    """Blank called ink at 80% recall when the label of a pixel is compared with the map that far down and right of it. Labels near the border drop out."""
    y, x = np.nonzero(label); a, b = y + round(down), x + round(right); k = (a >= R) & (b >= R) & (a < label.shape[0] - R) & (b < label.shape[1] - R); k &= (y >= R) & (x >= R) & (y < label.shape[0] - R) & (x < label.shape[1] - R)
    v, ink = p[a[k], b[k]], label[y[k], x[k]] == 2; return round(float((v[~ink] >= np.quantile(v[ink], 0.2)).mean()), 4)


if device == "cpu": torch.set_num_threads(8)
of_m6 = {}
for start in ("m6", "v3"):
    net = m.reader(home, start).to(device).eval()
    for name, (ct, label) in m.load(bench, m.WINDOWS).items():
        t = time.time(); p, seen = full_map(net, ct, label, start); h, w = (n // 2 for n in label.shape); parts = [np.s_[:h, :w], np.s_[:h, w:], np.s_[h:, :w], np.s_[h:, w:]]
        q = [best(p[v], seen[v], label[v]) if min((label[v] == 2).sum(), (label[v] == 1).sum()) > 20000 else None for v in parts]
        rows.append(dict(reader=start, window=name, scroll=m.WINDOWS[name], down=(b := best(p, seen, label))[0], right=b[1], fit=b[2], fit_unmoved=b[3], quarters=q))
        if start == "m6": of_m6[name] = b[:2]
        rows[-1]["blank called ink"] = [blank(p, seen, label, *v) for v in ((0, 0), of_m6[name], b[:2])]; print(rows[-1], round(time.time() - t), "s", flush=True)
out.write_text(json.dumps(rows, indent=1))
