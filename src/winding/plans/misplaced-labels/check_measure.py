"""check_measure.py: does the measure (first_design.py, same functions in misplaced.py) find a shift that is really there? Made-up papyrus with strokes at known places. No real data."""
import sys, time
import numpy as np, torch
from scipy.ndimage import gaussian_filter, shift
import first_design as m

torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 6); STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 200


def window(seed, size=1536):
    """21 layers of noisy papyrus. Strokes are 15 to 40 pixels wide and slightly brighter in the middle layers."""
    rng = np.random.default_rng(seed); field = gaussian_filter(rng.normal(size=(size, size)), 14); ink = field > np.quantile(field, 0.8)
    ct = np.stack([gaussian_filter(rng.normal(size=(size, size)), 1.5) for _ in range(21)]); ct = 100 + 22 * ct / ct.std()
    ct[7:14] += 14 * gaussian_filter(ink.astype(float), 1.0)
    return np.clip(ct, 1, 255).astype("u1"), np.where(ink, 2, 1).astype("u1")


# 1. The measure alone: a map moved by a known way.
rng = np.random.default_rng(5); a = gaussian_filter(rng.normal(size=(m.TILE, m.TILE)), 8); worst = 0
for d in ((14, 14), (-14, 14), (3.5, 0), (0, -7.2)):
    got = m.displacement(a, shift(a, d, order=3, mode="wrap")); worst = max(worst, abs(got[0] - d[0]), abs(got[1] - d[1]))
print(f"measure alone: largest error {worst:.3f} pixels"); assert worst < 0.15

# 2. The whole way: train on moved labels, test on another window.
data, test = {f"w{i}": window(i) for i in range(2)}, window(9); found = {}
for arm in ("0", "25", "50", "100", "100 turned"):
    t = time.time(); net, about = m.train(data, arm, 0, STEPS); at = np.median([p[:2] for p in m.place(net, *test)], 0); found[arm] = at
    print(f"{arm:11s} moved crops {about['crops with moved labels']:.2f} loss {about['loss at the end']:.3f} | down {at[0]:+.2f} right {at[1]:+.2f} | ap {m.score(net, *test)['ap']:.3f} | {(time.time() - t):.0f} s", flush=True)
assert np.abs(found["0"]).max() < 1 and np.abs(found["100"] - m.MOVED).max() < 1, "the measure does not find the planted shift"
print("the planted 7 pixels come out, down and right, and nothing where nothing was moved")
