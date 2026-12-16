# OneSheet — ink training data for overlapping papyrus surfaces

**Train:** [46 weighted masks and 950,153 STOS targets](https://github.com/praysimanjuntak/onesheet/releases/download/v0.4.0/onesheet-soft.zip) · [Matched PHerc0009B experiment](https://github.com/praysimanjuntak/onesheet/releases/download/v0.4.0/onesheet-9b.zip)  
**Compare:** [Offline visual explorer](https://github.com/praysimanjuntak/onesheet/releases/download/v0.4.0/onesheet-duet.html) · [CPU scoring kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.4.0/onesheet-duet.zip) · [All downloads and hashes](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.4.0)

An ink detector can score better by erasing strokes. OneSheet v0.4 lets you give uncertain edges less weight instead of discarding them, and check whether a method that reduces false positives on one surface also erases ink on the other.

**Soft** retains the full 618.8M-pixel support of Native. On 12 reference views it assigned 18.1% less weight to incorrect labels than uniform weighting with the same class budgets. It retained 2.1× as much correct narrow-stroke weight as the harder Core interior filter, at lower precision. **These are label results.** The two-seed decoder experiment did not beat unmodified Reader V3.

**Duet** pairs 207,417 nearby, separately annotated locations on PHerc0841 and PHerc1447. On PHerc0841, switching from Reader V3 to Argus V3 at 80% recall reduced blank-neighbor errors from 7.47% to 6.67%, but recovery of **both** inked points fell from 64.41% to 52.55%. On PHerc1447 the tradeoff reversed. These are not 207,417 independent letters or confirmed consecutive wraps.

![Paired reference crops, native CT and two surface readers](results/duet.png)

## PHerc0009B matched trial

Unzip `onesheet-9b.zip`. Try replacing only the training manifest in your [Villa STOS](https://github.com/ScrollPrize/villa/tree/c7de81c8636873ab51e2d16b2b1bedc640914077/vesuvius/src/vesuvius/ink_detection/stos) run. Each arm has 136,221 independent sample positions (21,607 ink, 114,614 blank) from 80 native training blocks and 11 source segments. They are **pseudo-labels, not traced polylines**. Always pass `--tube-radius 0`. Do not combine the arms. Example from the installed `villa/vesuvius` project, with `TRIAL` set to the absolute path of the extracted `onesheet-9b` folder:

```bash
for arm in uniform soft; do
  uv run --extra models python -m vesuvius.ink_detection.stos.train \
    --run "runs/9b-$arm" --manifest "$TRIAL/$arm.json" --tube-radius 0
done
```

`soft` is a fixed draw with inclusion probability proportional to the local confidence. `uniform` samples uniformly without replacement from the same nonzero-weight pool, matching counts **within each site, segment and class**. The arms share 123,462 positions; 12,759 per arm differ. `groups.csv` reports the budget and shared points. Identical point counts do not guarantee identical crops. Keep seeds, architecture, CT access, crop exclusion, number of updates and postprocessing fixed.

`20250919130642` is excluded, including 128³ training cells intersecting its valid mesh quad bounds expanded by 32 voxels. Recheck the actual input crop footprints, not just the centers. This does not remove exposure from a pretrained model. Train with public native 8.640 µm CT at level 0. The manifest points at S3; use a local copy of that same scan if necessary.

[Report a replication or failure](https://github.com/praysimanjuntak/onesheet/issues) with the two manifests, holdout, seed, model revision, coverage, matched recall, blank-neighbor errors, both-ink recovery and a failure crop. No independent training result is implied by this kit. See [source and credits](https://github.com/praysimanjuntak/onesheet/tree/v0.4.0) and the included LICENSE.

### Per-point normals

[Download the optional 9B normals kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.4.0/onesheet-9b-normals.zip) · [SHA-256](https://github.com/praysimanjuntak/onesheet/releases/download/v0.4.0/onesheet-9b-normals.zip.sha256). This is an **alternative representation of the exact v0.4 training arms**, not more data. Extract alongside, not over, `onesheet-9b`. Do not combine arms. Keep `--tube-radius 0`.

`soft.parquet` and `uniform.parquet` preserve the original rows, IDs, classes and coordinates and add `normals_zyx` with the **same list offsets** as `points_zyx`. A normal is a unit vector in native Z,Y,X order. It is the source mesh normal oriented toward denser material by the training-side CT profile, not a guaranteed recto sign or a measured ink direction. Use `p + d*n` for an offset of `d` native voxels; the point is already CT-refined. The files contain no evaluation labels or normals for the excluded `20250919130642` segment.

For NumPy, each arm's `.npz` flattens the original Parquet groups in row order. Use `offsets[j]:offsets[j+1]` for `scribble_id[j]`. Each point has `points_zyx` (global float32), `normals_zyx`, `ink`, `origin_zyx` (native 128³ block origin), `voxel_zyx` (local integer coordinates) and `point_id` (within the original OneSheet site). Use the floating points for normal-line sampling. For sparse voxel targets use `np.rint`, not truncation: nearest-even rounding keeps all 136,221 distinct targets per arm, whereas flooring loses 8 in uniform and 9 in soft.

```python
import numpy as np

with np.load("soft.npz") as d:
    origin = d["origin_zyx"][0]
    sel = (d["origin_zyx"] == origin).all(1)
    cube = np.full((128, 128, 128), -1, dtype=np.int8)  # -1 ignored, 0 blank, 1 ink
    cube[tuple(d["voxel_zyx"][sel].T)] = d["ink"][sel]
    offsets = np.arange(-4, 5, dtype=np.float32)
    rays = d["points_zyx"][sel, None] + d["normals_zyx"][sel, None] * offsets[None, :, None]
```

To rebuild with the public source checkout: unpack the original `onesheet-data.zip` under `data/` and `onesheet-9b.zip` in the checkout, then run `uv run --frozen normals.py --trial onesheet-9b`. The builder checks both source digests and joins exact float32 positions inside each original site, segment and class. The kit has its own checksum because it was added after v0.4.0. [Source and trial protocol](https://github.com/praysimanjuntak/onesheet#pherc0009b-matched-trial). Derived labels and geometry CC BY-NC 4.0; see LICENSE.

## PHerc0009B CPU training result

A local test of the two published arms, **not an external replication**. To ask whether point selection changes the learnable signal, fit a small classifier from scratch to each arm. Each example sees just 13 raw CT intensities along its oriented surface normal, offsets −6 through +6 voxels, and their quadratic products. No coordinates, confidence, pretrained model or in-plane context enter the classifier. Every train and test block is checked against the published CT digest.

| Training labels | Mean block ROC AUC | Mean block AP | Reversed normal AUC | Blank partner errors |
|---|---:|---:|---:|---:|
| Uniform | 0.57984 | 0.28284 | 0.57988 | 67 / 93 |
| Soft | 0.58387 | 0.28389 | 0.57427 | 64 / 93 |

Soft improved mean block AUC by **0.00403** (14 of 17 blocks; paired 95% block-bootstrap interval +0.00195 to +0.00622). Eight additional matched draws all favored Soft (+0.00124 to +0.00674), but they reuse the **same test blocks**. This is a small effect in a weak, surface-conditioned probe. The direction reversed when the sampling normal was flipped at evaluation. The secondary blank counts cover just six blocks at 80.65% positive-member recall.

Evaluation is on 40,825 OneSheet test points beyond a one-block gap on the same scan. The test labels share the training teacher. `20250919130642` is excluded from both training and evaluation, not the test segment here. This does not establish improved 3D placement, generalization to another scroll or a reading gain.

[Fixed protocol](https://github.com/praysimanjuntak/onesheet/blob/e842887871/profile_protocol.json) · [Per-block scores](https://github.com/praysimanjuntak/onesheet/blob/main/results/profile-probe.csv) · [Summary](https://github.com/praysimanjuntak/onesheet/blob/main/results/profile-probe.json) · [Fitted coefficients](https://github.com/praysimanjuntak/onesheet/blob/main/results/profile-models.json) · [Exploratory redraws](https://github.com/praysimanjuntak/onesheet/blob/main/results/profile-redraws.csv)

From the current source checkout, unpack the original `onesheet-9b.zip` in the checkout and `onesheet-data.zip` under `data/`. The first command streams 97 public CT chunks into memory (194 MiB total transfer). To include eight additional draws, unpack `onesheet-soft.zip` under `data/` and use the second command instead.

```bash
uv run --frozen profile_probe.py --trial onesheet-9b
uv run --frozen profile_probe.py --trial onesheet-9b --redraws data/duet/soft/points.parquet
```

## Soft: training with uncertain edges

Unzip `onesheet-soft.zip` into `data/` in a fresh checkout. Use `data/duet/soft/train.json` for four-scroll STOS training with `--tube-radius 0`. For a reader loss use `data/canvases/<sid>.png` and `data/duet/soft/<sid>.png` together. The first is a class (0 ignore, 1 blank, 2 ink); the second is an integer weight in quarters. **It is not an ink probability.**

```python
import numpy as np
from PIL import Image

sid = "20250108000000"
labels = np.asarray(Image.open(f"data/canvases/{sid}.png"))
quarters = np.asarray(Image.open(f"data/duet/soft/{sid}.png"))
ink = labels == 2
weight = quarters.astype("float32") / 4
# For a supervised crop: (per_pixel_loss * weight).sum() / weight.sum()
```

`canvases.csv` maps each surface to its native volume URL. For the largest images use `core_data.read_png` after checking archive hashes. A proposed class receives one quarter for each completely agreeing square of radius 0, 2, 4 and 8. Missing pixels break agreement. A close cross-render contradiction caps weight at ¼, never reverses a label. Each maximum-weight pixel is in Core. The training pack covers PHerc0139, 0009B, 0500P2 and 0814 only.

`points.parquet` carries 1,131,217 train anchors with native `z,y,x`, `site`, original `point_id`, `segment`, `ink`, `quarters` and `sampled`. The 72,095 anchors not supported by their registered class get zero. Keep all positive weights for your own weighted loss. For standard STOS, `stos.parquet` is one reproducible draw (seed 4161226) from those weights, retaining all 811,008 Core points. STOS also reweights by scribble and class, so sampling does **not** reproduce a weighted loss. `tiles.npz` contains the exact quarter weights on the 512 V3 training crops. [Counts](results/soft.json) · [per-view controls](results/soft-references.csv).

| Local selection rule | Weighted ink precision | Correct reference ink mass | Narrow ink mass | Error mass vs matched uniform |
|---|---:|---:|---:|---:|
| Native | 83.0% | 66.8% | 30.8% | same |
| Core interior | 90.4% | 45.7% | 9.8% | −39.7% |
| Soft | 86.2% | 57.2% | 20.5% | −18.1% |

All 12 previously used reference views over six objects, pooled by pixel, **without** the additional cross-render cap. Each rule has its own budget: uniform assigns equal weight within each view and proposed class, totaling the same mass as that rule. Soft put 850,013 units on wrong labels vs 1,037,683 expected; lower in 12/12 views. Correct ink mass divides weighted true positives by *all* reference ink, not by kept pixels. Narrow means continuously labeled ink bounded by blank within eight pixels on both sides along at least one axis. Only 4,089 reference pixels qualified: Soft retained 838.5 units vs Core's 399, not twice as many newly discovered strokes. Narrow does not measure faintness.

![Reference, Native, Core and Soft on all twelve views](results/soft-labels.png)

## Duet: which surface carries ink?

Download `onesheet-duet.html` and open it locally to inspect 11 examples. The self-contained `onesheet-duet.zip` includes it and the following CPU workflow. You do not need to download the CT or any model weights to score an existing prediction.

```bash
unzip onesheet-duet.zip
cd onesheet
uv run --frozen verify_duet.py
uv run --frozen duet_score.py 1447 --baseline reader
uv run --frozen duet_score.py 0841 --baseline lift9
```

For your own reader, feed `data/duet/pack/<scroll>-queries.npz` to your prediction code. Both `zyx` and `normal_zyx` are `(N, 2, 3)`, level-0 points and mesh normals (not guaranteed to point toward ink). Save finite scores as an `(N, 2)` NumPy array in original A/B order. Larger means more likely ink. Use `uv run --frozen duet_score.py 1447 --scores my_scores.npy`, or `--volume path/to/level0.zarr` for a complete 3D ZYX Zarr **array** or `.npy` volume. For local crops add `--origin Z Y X`. Volume sampling uses nearest native voxels. Unwritten Zarr chunks have the array's fill value; verify coverage before scoring. Do not use either mate's class, pair membership or reference normals to select a model response in a mesh-free comparison.

[Protocol](duet_protocol.json) · [384 results](results/duet.csv) · [paired intervals](results/duet-bootstrap.json) · [blinded sections](results/duet-review.png) · [visual calls](duet_review.json) · [key](results/duet-review.csv) · [example coordinates](results/duet-examples.json).

| Scroll | Pairs | Ink + blank | Both ink | Both blank | CT flag | 256³ blocks |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0841 | 12,738 | 6,359 | 725 | 5,654 | 764 | 14 |
| PHerc1447 | 194,679 | 77,021 | 13,304 | 104,354 | 25,136 | 42 |

These are **evaluation only**, a new analysis of previously inspected controls, not a fresh blind trial. Each endpoint has its own public reference. No blank is inferred from nearby ink. Unlike the 5.52M nearly coincident render links used for training, these points are 12–56 native voxels apart. The models are scored on the same points, but surface readers get published geometry and 3D readers do not. This is not the official 3D prize harness.

* `<scroll>.parquet` has A/B segment ID, native row and column, XYZ, normals, class, narrow flag, separation, CT votes and midpoint cell IDs. `surfaces.json` gives origins, hashes and source URLs. Sample every second pixel in supervised regions, require valid cells, project along normals in both directions, and prefer small lateral offset with a distance penalty. Require normal dot ≥0.90, displacement alignment ≥0.92 to both normals and ≤3.5 voxels transverse to the mean normal. No endpoint UV is reused. Nearby endpoints can still be correlated, misregistered or separated by intermediate sheets.
* `gap_votes` counts five parallel CT profiles showing two high-density regions and a single resolved trough. At least four votes flags a candidate. **Not verified adjacency**: a blinded AI visual spot check found clear separation in only 12/32 flagged versus 4/27 other sections, one example per 128³ review cell. Neither grades nor judgments alter the all-pair score. PHerc0841 has no both-ink pairs in its flagged subset.
* At each operating point use the first threshold reaching 70% or 80% recall across all positive endpoints on that scroll, preserving ties. Freeze that threshold across strata. `neighbor_error` is the fraction of blank partners predicted ink in mixed pairs, not proof of causal bleed. `both_recovered` requires both ink partners. `blank_pair_error` counts any error on two blanks. Abstentions are charged as errors; an unattainable threshold is reported as null. AP and mixed-pair ranking are separate from these operating-point measures.

| 80% endpoint recall | 0841 neighbor error ↓ | 0841 both recovered ↑ | 1447 neighbor error ↓ | 1447 both recovered ↑ |
|---|---:|---:|---:|---:|
| Reader V3 | 7.47% | 64.41% | 25.96% | 63.08% |
| Reader V3 + plane smoothing | 7.19% | 62.76% | 24.17% | 64.39% |
| Argus V3 | 6.67% | 52.55% | 28.04% | 68.54% |
| STOS (raw CT) | 73.33% | 68.97% | 78.16% | 59.64% |
| Lift9 v11a (raw CT) | 79.70% | 69.24% | 77.64% | 66.23% |

**The smoothing test did not pass.** Averaging Reader V3 with a 0.10 mm Gaussian mean in the surface plane reduced mixed-pair error on 1447 by 1.79 percentage points (1,000 paired 256³ block draws, 95% interval −2.86 to +0.02 points). On 0841 it cost 1.65 points of both-ink recovery, beyond the preset one-point allowance. The narrow endpoint had only 33 positives on 1447 and none on 0841. Intervals refit the cutoff inside each draw, omitting undefined ratios. They describe within-scroll uncertainty only.

The separate `-reject` check discarded rays with two prominent CT peaks within ±7 layers, leaving only 74.3% of ink accessible on 0841. The `-half` check halves scores there instead. Neither is a default. `-max4` reports the maximum over ±4 native normal offsets for 3D readers only. The supplied STOS model was trained at higher resolution. It and Lift9 use raw 128³ windows on a fixed 64-voxel grid, point readout in the central 64³, no overlap blending. Each point selects the same window irrespective of its partner.

### Whole-view transfer

[All reader scores](results/duet-transfer.csv) · [blank-error caps](results/duet-fixed.csv). Both anchored decoder arms use the v0.3 recipe, same seeds 42 and 93 and identical registered labels; only the supervised weights differ. Soft vs registered AP averaged 0.8252 vs 0.8256 on PHerc0306B/0846B; stock Reader V3 scored 0.8297 and Argus V3 0.8388. These are means of views within scrolls, then equal scrolls. Do not replace the public reader with these experimental adapters.

On all eight full views over four scrolls, [Argus V3](https://huggingface.co/ruiconte/argus-v3) beat Reader V3 in recall at a 10% blank error cap (73.64% vs 70.37% equal-scroll). At 2% it lost on PHerc0306B w074 and PHerc0846B z11. These are exploratory per-view cutoffs, not deployable thresholds. Panels below show a fixed crop rule on every view, not the best-looking results.

![Stock Reader, Soft training and Argus across four scrolls](results/duet-transfer.png)

## Native and Core

OneSheet turns [Domenico Russo’s Reader v2 labels](https://huggingface.co/datasets/domenicor046/reader-v2-labels/tree/112fe71eb71bcd382a793f61bb53ab4b18313b47) into a registered **2D training set** and a spatially split **3D point and pair dataset**. It addresses two different ways a training label can land in the wrong place: a shift along the rendered sheet, and a jump to a nearby sheet. It does not add new manual ink tracings.

**What improved:** registered masks agree better with the reference labels on five native PHerc0139 control windings and a PHerc0343P infrared control. The 3D filter selects more visibly separated pairs in a blinded visual spot check. **What did not:** the small 3D reader did not reduce neighboring-sheet false positives, and the matched Reader V3 trial did not improve reading. Keep unmodified Reader V3 rather than replacing it with these experimental weights.

## Choose an artifact

| File | Use |
|---|---|
| `onesheet-soft.zip` | Native labels plus weight images, STOS manifest, sampled points, full point weights and training-crop weights. |
| `onesheet-9b.zip` | Matched training control and Soft arms for PHerc0009B only. |
| `onesheet-duet.zip` | Stand-alone CPU evaluation kit with label-free queries, paired references, model score replay and offline explorer. Extract in a clean directory. |
| `onesheet-duet-models.zip` | Four decoder updates on the same registered targets, with and without confidence weights, for reproduction only. |
| `onesheet-core.zip` | Conservative masks, original UV correspondences, view flags, 811,008 filtered STOS training points, 5,033 adjacent-surface pairs, 512 matched label crops and hashes. |
| `onesheet-core-models.zip` | Four experimental Reader V3 decoder/head updates, training histories, protocol and new control manifests. |
| `onesheet-native.zip` | 46 native training canvases with 75,293,199 ink and 543,504,575 background pixel labels. One manifest and lossless class PNGs. Optional conversion to Reader-style Zarr. |
| `onesheet-data.zip` | 1,131,217 training and 225,272 test point targets. STOS manifests and Parquet; 11,311 candidate cross-surface pairs including 7,607 passing a local consistency check. Source, crop and review records. No CT download needed to inspect the coordinates. |
| `onesheet-code.zip` | Builder, checker, reference reader, figures and numeric results. |
| `onesheet-weights.zip` | Six small experimental U-Net checkpoints, with seeds, update counts, training losses and settings in the code. Reproduction, not a recommended reader. |
| `onesheet-v3.zip` | Four Reader V3 decoder checkpoints, matched original/corrected patch masks, training histories, tile coordinates, control windows and hashes. No raw scans. |

Use Python 3.13 and [uv](https://docs.astral.sh/uv/). From the directory containing the downloads:

```bash
shasum -a 256 -c SHA256SUMS
unzip onesheet-code.zip
cd onesheet
uv sync --frozen --extra test
unzip ../onesheet-data.zip -d data
unzip ../onesheet-native.zip -d data
uv run --frozen verify.py data/release
uv run --frozen --extra test -m pytest -q test_onesheet.py
```

**Use Core.** From the code directory:

```bash
unzip ../onesheet-core.zip -d data
# Includes CT-free verification against the original onesheet-data.zip training groups.
uv run --frozen verify_core.py
uv run --frozen canvases.py zarr --folder data/consensus/pack --sid 20250108000000 --output data/core-zarr
```

For STOS, use `data/consensus/pack/train.json` with **`--tube-radius 0`**. Leave the test split unchanged. For 2D supervision, `data/consensus/pack/canvases.csv` maps each segment to its public native surface-volume URL. Values in `<sid>.png` are **0 ignore, 1 background, 2 ink**; an ignored pixel is not blank papyrus. Do not combine the full and filtered packs as extra examples.

```python
import numpy as np
from pathlib import Path

root = Path("data/consensus/pack")
with np.load(root / "20250925204843-20250926165636.npz") as p:
    different = p["class_a"] != p["class_b"]
    # Native integer (row, column) in the two original canvases, respectively.
    uv_a, uv_b = p["a"][different], p["b"][different]
    print(uv_a.shape, uv_b.shape)  # both (15017, 2)
```

These are candidate **near-coincident renderings**, not the adjacent-sheet STOS pairs. Use them to inspect contradictions, join duplicate observations before splitting data, or abstain. A close match alone is not sufficient evidence of a shared sheet, and absence of a match is not proof of train/test independence.

**Try the Reader V3 experiment.** From the code directory, only the `onesheet-v3.zip` artifact is needed. This reconstructs one ordinary Villa checkpoint with no changes to the architecture. Compare to `data/v3/base.pth` rather than assuming the update helps.

```bash
unzip -o ../onesheet-v3.zip -d data
uv run --frozen v3_data.py base
uv run --frozen --extra train v3_reader.py merge data/v3/adapters/corrected-42.pt data/v3/onesheet-42.pth
```

**2D training.** Each PNG has the same height and width as the native `surface-volumes` entry in `data/canvases/canvases.csv`. A pixel is **0 = ignore, 1 = pseudo-background, 2 = pseudo-ink**. A normal image viewer will show these values as almost black. Do not treat 0 as a negative. The CSV records both canvas dimensions and the layer index, not an assertion of physical ink depth.

```bash
# Materialize one segment into a new output tree. Omit --sid for all 46.
uv run --frozen canvases.py zarr --sid 20250108000000 --output data/example
```

The command writes `<object>/<segment>/<segment>_{inklabels,supervision_mask}.zarr`, sparse level `0` arrays with 0/255 targets on the middle plane. Use the CSV's native surface-volume URL for the input. This is a new, coverage-limited split, not a directory to overlay on the original Reader v2 train/test split.

**3D training.** `data/release/train.json` is a manifest for [villa STOS](https://github.com/ScrollPrize/villa/tree/c7de81c8636873ab51e2d16b2b1bedc640914077/vesuvius/src/vesuvius/ink_detection/stos). Use **`--tube-radius 0`**: the Parquet rows group independent samples per site, segment and class, **not connected polylines**. Nonzero tubes could connect unrelated points. The optional `grown` field is absent: these are seed point sets for the loader, not human scribbles. `source=reader-v2-pseudo` identifies them. The `test.json` manifest is for evaluation only. Full STOS training needs the upstream VC reader and its training environment; the included reference reader does not.

```python
import pyarrow.parquet as pq
pairs = pq.read_table('data/release/train/pairs.parquet', filters=[('stable', '=', True)])
# For contrastive training take opposite-class pairs; keep both-ink pairs for controls.
import pyarrow.compute as pc
opposite = pairs.filter(pc.not_equal(pairs['a_ink'], pairs['b_ink']))
print(len(pairs), len(opposite))  # 6505, 2340
```

Each endpoint has absolute native level-0 `z,y,x`, binary class, source segment, CT contrast and a zero-based point index in `samples/<site>.npz`. Both endpoints have their **own** source label. Do not infer a negative just because its neighbor is positive. `votes` is a count out of nine, `stable` a geometric filter, not an ink-confidence probability. Neighbor IDs can recur in different matches. Companion NPZ: `xyz` and `source` are local XYZ **after** and **before** the normal correction, `normal` points toward the denser side, `rc` is native render row/column, `segment` indexes the site's `segments`, `y` is the pseudo-label and `pairs` contains point-index pairs. Add 128 times the reversed `index` from `provenance.json` to recover global XYZ. STOS `points_zyx` and the pair Parquet already contain global coordinates.

## Evidence 1: where labels land on the page

### Core: conservative labels and a cross-render training graph

[Per-segment counts](results/core.csv) · [74 overlap tables](results/overlap.csv) · [3D subset](results/core-stos.json) · [crop rules and coordinates](results/core-gallery.json)

![Conflicts in four training objects](results/core-gallery.png)

For illustration only: for each object, the pair with the largest raw number of conflicts, then its most conflict-rich 512-pixel grid cell. B is shown only where matched into A. All release totals use **every** accepted match, not these examples.

1. Sample native pixel `(4r+1,4c+1)` at the original mesh coordinate `(pixel+0.5)/20`. Use complete, supervised, train-side cells with local area factor between 160 and 840. Between meshes of the same object require mutual nearest neighbors in XYZ under 3.5 native voxels and normal dot product above 0.98. No labels are used to decide whether the two classes agree until after this geometric match. Endpoints can recur across different mesh pairs.
2. Of 5,517,413 links, **86,126 disagree** (1.56% of all links, 18.65% of the 461,775 with at least one ink label). In `<A>-<B>.npz`, `a` and `b` are full-resolution signed 32-bit pixel coordinates, `class_a` and `class_b` are the original registered classes, and `gap` is rounded float16 separation in voxels. `<sid>-views.png` has one pixel per 4×4 block: 0 no evidence, bit 1 agreement, bit 2 conflict, 3 both across multiple neighbors.
3. Keep a proposed label only if its entire 17×17 neighborhood carries that class, including the corners. Eight pixels is the largest rounded shift in these masks. The retained label therefore also agrees with the unshifted proposal. **This is selection, not relabeling.** The interior rule retains 494,324,710 positions. Remove a further 721,029 positions in conflicting 4×4 blocks to get 493,603,681 targets: 39,135,729 ink and 454,467,952 background. Core keeps 79.8% of all registered positions but only 52.0% of ink. This can remove thin strokes.
4. Keep an original 3D training anchor only if the nearest Core pixel in its own segment carries its class. Preserve the original absolute ZYX coordinate and group ID. `pairs.parquet` keeps pairs only when both endpoints pass, including 3,410 geometrically stable pairs, 990 of them opposite-class. Pair indices still refer to the **original** samples. All 333 training sites remain. The separate 72-site test set is never filtered.

### What the filters actually change

On original reference controls, compare the same high-resolution teacher, with known native annotations or infrared traces. The tables below test the **interior rule**, not the additional overlap veto. No withheld pixel counts as a correct decision. Annotations are not inputs to the rule. For a matched comparison, keep exactly the same number of predicted positives and negatives per view, uniformly within each predicted class. Random counts are analytic expectations, not simulation. This measures agreement with annotations, not a guarantee of physical ink or teacher independence.

| Reference set | Registered → retained | Ink precision | Errors after filtering | Expected errors at matched class counts |
|---|---:|---:|---:|---:|
| Five PHerc0139 windings | 4,350,569 → 3,222,864 | 89.8% → 95.2% | 262,178 | 408,184 |
| PHerc0343P IR | 1,935,705 → 1,742,887 | 73.9% → 78.8% | 54,660 | 81,945 |
| Three PHerc0841 views | 3,426,476 → 2,683,867 | 74.2% → 83.9% | 155,817 | 251,778 |
| PHerc0009B, 0814, 0500P2 | 3,394,952 → 2,794,506 | 85.3% → 94.1% | 53,929 | 131,365 |

Pooled over 12 views, the interior rule produced **526,584 disagreements vs 873,272 expected** at matched per-view class counts, a 39.7% reduction. It recovered 45.7% of all reference ink versus 66.8% before filtering. The views overlap; these are descriptive pixel counts, not independent trials. [First nine views](results/core-check.json) · [panels](results/core-check.png) · [three additional objects](results/selection.json) · [panels](results/selection.png).

The separate [witness check](results/core-witness.json) uses the CT-checked PHerc0841 overlap below, restricted to both teacher classes known and gap <3.5 voxels. Where teachers disagreed, 22/42 endpoint labels disagreed with their own human reference. Where they agreed, 238/3,634 did. **Only 21 conflicting pairs in one physical patch**; this supports treating conflicts as warnings, not an extrapolated correction rate. No CT-profile gate was applied to the 5.52M training links.

### Why the release uses a fixed rule

An experimental [context ranker](results/selector.json) learned from five PHerc0139 windings only. Two regularized logistic models rank positive and negative label reliability from local occupancy over six scales, without CT or V3 scores. On the three additional objects, with identical per-class counts, it gave 51,459 errors versus 53,929 for the interior rule but **lost on PHerc0814**. It also selected more false positives on all three. It failed the [predefined all-object test](selection_protocol.json).

A [separate negative-only check](background_protocol.json) used five eligible PHerc1667 windings, with 4× downsampling of the 2.399 µm teacher and human labels in the same frame, not a native rescan. w013 had no published validation array. At 2,391,929 selected negatives, the ranker mislabeled 94,872 ink pixels as blank versus 90,549 for the interior rule. It lost on four of five windings. [All outcomes](results/background.json) · [examples](results/background.png). Neither learned selection experiment altered the release masks.

### Original registration check

A plain image resize loses the half-cell translation of the mesh exporter. We apply the [Thomas–Chicoineau transform](https://github.com/slchicoineau-creator/tifxyz-canvas-map), also documented by [inkbench](https://github.com/inksweep/inkbench/blob/b391e2f94dc5564f9c7abe939f6f4030c15652ac/docs/benchmarks.md#label-transfer). The transform is prior work. The contribution here is its application to usable training targets, paired 3D associations and validation. These source meshes have a 20-voxel grid step. For a native/fine size ratio `rho` per axis the correct fine pixel is `(p_native + 10.5) / rho - 10.5`. To sample a mask that has already been area-resized, read at `p_native + 10*(1-rho)`; the dense release rounds that displacement to the nearest pixel, usually 7 or 8. Do not shift already registered targets again.

The 46 canvases keep positions with supervised source and destination, a complete local mesh cell, a bounded cell span and training-side coordinates. The correction changes **3,358,389 class assignments** among 618,797,774 retained pixels. These are not 3.36 million verified errors. The canvases overlap, are not unique area and do not use the stronger 3D point selection.

| Reference | Common pixels | Plain mask IoU | Registered mask IoU |
|---|---:|---:|---:|
| PHerc0139 w035 | 944,430 | .536 | .551 |
| w039 | 494,106 | .643 | .651 |
| w040 | 1,392,373 | .625 | .640 |
| w041 | 481,708 | .648 | .664 |
| w044 | 1,037,952 | .788 | .811 |
| PHerc0343P infrared | 1,935,705 | .517 | .527 |

[Counts and thresholds](results/mask_check.json) · [Full-supervision continuous teacher comparison](results/references.json) · [All six crops](results/references.png)

The five PHerc0139 windings are not among the training canvases. We recreated the Reader v2 floor/ceil area pooling and thresholds (≥128 positive, ≤64 negative) from the team’s 2.399 µm maps within the official 9.362 µm supervision, and used the points supported in both arms. This measures registration, not a trained-model gain. Across 4,350,569 common pixels, false positives fell from 145,458 to 126,829 and misses from 429,292 to 414,763. For PHerc0343P we used the **actual** Reader v2 mask on a held-out fragment and [independently registered infrared tracing](https://github.com/DomRusso2/ir-truth-9um/tree/7e96b969d3a1407504db4826543136573bda78b8). Misses fell from 65,496 to 63,243 but false positives rose from 40,574 to 40,865. One exposed fragment is not proof of ink depth in a roll. These are separate registration checks added after the reader trial.

![Pairs of before and after crops. White: overlap; orange: missed ink; blue: extra ink; dark navy: ignored.](results/mask_check.png)

White = overlap, orange = missed, bright blue = extra, dark navy = excluded. The crops were chosen for reference ink density, not prediction quality. All common pixels, not just these crops, enter the table.

## Evidence 2: candidate surfaces in native CT

| Source | Train / test blocks | Train points | Test points | Train / test candidate pairs |
|---|---:|---:|---:|---:|
| PHerc0139 | 100 / 25 | 505,388 | 111,192 | 7,499 / 1,452 |
| PHerc0009B | 80 / 17 | 162,886 | 40,825 | 685 / 205 |
| PHerc0500P2 | 66 / 11 | 176,079 | 15,158 | 523 / 23 |
| PHerc0814 | 87 / 19 | 286,864 | 58,097 | 809 / 115 |

We sampled 540 native, nonoverlapping 128³ CT blocks near multiple labeled segments and retained 405 with at least 24 points of each class. This enriches for ink and is not a representative estimate of prevalence. Train/test are separated along native z by at least one entire block. The first excluded z is 6528, 6272, 5248 and 3712 respectively in table order. PHerc0009B `20250919130642` is excluded, including CT cells touching its valid mesh quad bounds plus a 32-voxel margin. The source teacher is shared between splits. This is not an independent manual-label test.

At each valid mesh cell we sample a 2-voxel lattice, reject ambiguous mask boundaries and use the sign of the CT profile averaged over the training part of a segment to orient the sampling normal. The two sides of a mesh cannot be inferred reliably from vertex order alone. We search at most three whole steps for a material entry with a half-voxel offset, reject weak interfaces, near-duplicate surfaces and colliding target voxels. [16 checks](results/render_check.json) against the team's native CT renders gave correlations .993–.999 before this normal refinement. This checks the coordinate frame, not ink. [Source checks](results/registration.json) verify the within-sheet remapping against original fine predictions, not independent truth.

Candidate pairs are mutual nearest matches across two segments with consistent normals, 8–36 voxels apart, and a central CT profile with material and a gap. A match can skip a wrap. In [100 initial cross sections](review.json), wide matches were especially ambiguous. The secondary `stable` filter requires separation ≤16 voxels and material–gap–material evidence on at least seven of nine parallel rays within five voxels. It keeps 6,505 training and 1,102 test pairs. It favors well-separated surfaces; do not use rejection as evidence that a region lacks ink.

**Blinded appearance check:** in 106 additional randomized examples from 87 previously unreviewed blocks, 48/53 passing vs 27/53 other matches had visibly separated bands at the markers. One AI visual reader, no labels or pass/fail displayed, equal group counts within object; distances are visible in the images. Some blocks contributed to both groups. Not human adjudication or a physical truth set. [Selections](blind_review.json) · [key](results/blind.csv) · [panels 1](results/blind0.png), [2](results/blind1.png), [3](results/blind2.png), [4](results/blind3.png).

## Evidence 3: controlled 3D reader trial — negative on the main endpoint

[Fixed protocol](protocol.json) · [all scores including individual seeds](results/heldout.csv) · [block uncertainty](results/bootstrap.json) · [transfer scores](results/transfer.csv)

A 229,649-parameter 3D U-Net reads only raw 128³ CT, not meshes. All arms used the same registered 2D targets and selected anchors, 1,800 AdamW updates per seed, seeds 42 and 93, two blocks per update, class-balanced samples, flips and XY transpose. `band` trains at the original mesh with ±1 normal samples. `surface` centers the same band at the CT entry. `paired` also replaces 128 of 512 randomly matched positive/negative pairs with opposite-class neighbors if the block has at least four at distance ≤22 voxels. All use the same BCE and pair ranking loss. The later nine-ray flag was **not** used to choose training points. No checkpoint selection on the test set. Ensemble results average logits.

| Model | Negative member above threshold at 80% positive recall | Positive ranked above neighbor | AP on all test anchors |
|---|---:|---:|---:|
| Original band | 289/406 (71.2%) | .660 | .188 |
| CT entry | 310/406 (76.4%) | .663 | .200 |
| CT entry + pairs | 309/406 (76.1%) | .631 | .206 |

The primary comparison missed its 25% relative reduction target: **+4.93 percentage points** false positive rate instead, paired 95% block-bootstrap interval −15.58 to +17.00 points. Only 28 test blocks had opposite-class pairs. This is a pseudo-label metric at matched recall, not known ghost ink. Eleven test pairs had two positive labels. Both members were retained for 11, 10 and 11 of them, respectively. The AP difference does not establish a better reader.

Transfer point AP, original band → paired: PHerc0841 .420 → .424, PHerc1447 .502 → .516, PHerc0343P .392 → .430. Corresponding paired ROC-AUCs .540, .490 and .488 are near chance. No readable text gain. Each strip is a fixed 384×640 reference-rich window chosen before inference. Some pixels near input boundaries see a padded context, and the three PHerc0841 segments overlap. Treat these as local controls, not a leaderboard or whole-scroll test. [Source and crop definitions](results/controls.json). Same sigmoid scale on every prediction: [0841 w00](results/20260220213127.png), [ag896](results/20260220214732.png), [ag405](results/20260221022814.png), [1447 w058](results/w058.png), [w060](results/w060.png), [0343P](results/20250511003658.png).

## Evidence 4: Reader V3 transfer

[Fixed comparison](v3_protocol.json) · [all 30 results](results/v3.csv) · [paired AP intervals](results/v3.json) · [base model](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) · [published training list](https://github.com/DomRusso2/reader-v3/blob/main/train_config.json)

We retrained the decoder and ink head of Domenico Russo's Reader V3 (4,322,465 of 34,546,498 parameters), not the 3D fusion stem or encoder. **Two seeds × two targets**: the original Reader v2 masks versus registered masks. Both arms saw the same 512 nonoverlapping 384×384 crops within their respective canvases, 128 per training object from 44 of the 46 segments. Half were sampled uniformly from the eligible pool, half enriched for changes. Of 58,564,189 common supervised pixels, 736,387 changed class. This measures targeted fine-tuning on a subset, not retraining from scratch on all 619 million pixels. Reader V3 had already trained on data from these four objects.

Each run used 384 AdamW updates over three passes, effective batch four, learning rate 0.00005 with warmup and cosine decay, flips and transposition, ±2 layers of depth jitter and BF16 autocast. Both losses used smoothed BCE plus Dice and quadrupled the weight at disagreements. Each seed shares input order and augmentation between arms. Fully frozen features were computed once for both decoders. No checkpoint or layer selection based on test labels.

| Reader | PHerc0841 AP | PHerc1447 AP | Equal-scroll AP | ROC-AUC | False positives at 80% recall |
|---|---:|---:|---:|---:|---:|
| Unmodified V3 | .7530 | .6709 | **.7119** | .8395 | **29.57%** |
| Original targets | .7316 | .6651 | .6983 | .8338 | 30.75% |
| Registered targets | .7313 | .6592 | .6952 | .8297 | 31.62% |

Both corrected runs scored below unmodified V3 on all five views. Corrected minus original AP was −0.0031 overall. The paired 95% block intervals for that difference were below zero on both PHerc1447 windings and crossed zero on all three PHerc0841 views. **Registration improved the mask comparisons above, not downstream transfer under this recipe.** This is not evidence about every use of the data.

Neither evaluation scroll appears in the base checkpoint's training list or our fine-tuning data. Score all 10,956,211 supervised pixels across five maps (2,740,534 positives), not just the display strips. These pixels are correlated, and the three PHerc0841 views can overlap. PHerc1447 references are model-assisted refinements, not independent optical truth. The two PHerc1447 windings use reversed layers 20→4; the three PHerc0841 surfaces use forward 6→22. PHerc0343P IR is reported separately because the base saw that segment. Inputs use per-tile robust normalization, stride 192, FP16 inference and a floored Hann blend. Scores use 16-bit probabilities, all labeled pixels, indivisible ties and the first threshold reaching 80% recall per window. These are not leaderboard scores from an 8-bit CLI. Average metrics over seeds and views within each scroll first, then over the two scrolls. The AP intervals use 1,000 paired resamples of 384-pixel blocks within each view and 11-bit score bins, not independent scroll trials.

Exploratory stroke edges: rank two pixels 15 px apart spanning a clean transition, eight consecutive labeled pixels on each side, along rows or columns, ties worth half. Across 90,770 comparisons the equal-scroll rate was .8006 for V3, .7957 original and .7873 corrected. The IR reference has ignored margins, so no such statistic. Fixed seed-42 panels use the same display scale per panel, set by the base reader. A brighter bridge on [0841 w00](results/v3-20260220213127.png) does not fix the open gap. See [ag896](results/v3-20260220214732.png), [ag405](results/v3-20260221022814.png), [1447 w058](results/v3-w058.png), [w060](results/v3-w060.png) and [0343P IR](results/v3-20250511003658.png).

### When two annotations disagree

An exploratory check after the main trial, on **one** PHerc0841 overlap. A single prediction can appear to improve or regress depending on the reference. Use this [review table](results/v3-overlap.csv) to inspect corresponding native row/column, XYZ, class, profile fit and each reader's 16-bit scores, not as a training set. The two projections are not proven to denote the same microscopic point.

![Two traces, disagreements and Reader V3 predictions](results/v3-overlap.png)

Using a four-pixel sampling grid on supervised areas, find mutual nearest 3D points under 5 voxels apart with normal dot product above .98. Only w00 and ag896 had matches. Across 4,825 geometric candidates, aligning seven shared CT layers by the rounded normal offset reduced median profile mean absolute error from 34.0 to 10.14 gray levels. Require both profile standard deviations ≥10, correlation ≥.8 and aligned error ≤20. Of 3,482 retained candidates, 407 had different labels. No pair was dropped for annotation disagreement. Possible causes include boundary choices, residual registration and different render depths. This is **not** an estimate of annotation error.

Averaging unmodified V3's two scores improved AP against w00's labels (.9181 → .9612) and reduced it against ag896's (.9284 → .8627). [Results for all five readers](results/v3-overlap.json). Do not merge these predictions by default or count two traces of a stroke as independent evidence.

## Evidence 5: independent reader transfer with Core

[Fixed protocol](core_protocol.json) · [90 per-view measurements](results/core-reader.csv) · [block intervals](results/core-reader.json)

Two completely different scrolls from the original test. The new [Vincent Lemonnier reference data](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels/tree/e5db4e3708dcc9d2377953e48ec13173981775a6) supply both PHerc0306B retracings and the PHerc0846B z11lasagna hand strokes. Use `origin_label.png` only, not machine-generated labels or masks filtered by agreement with V3. The tracers used model assistance; these are not unassisted optical ground truth. Neither scroll is in the V3 training manifest or our training set.

The published z11 picture is a reversed-row crop. Its literal grid-step formula did not reproduce the supplied `points.npz`. Using endpoint alignment **after undoing the crop and reversal** (`i * (nodes−1)/(full_pixels−1)`) reduced median XYZ residual from 2.556 to 0.00017 voxels. All 3,794,860 positions with complete mesh support matched to within 0.001 voxels; 89 labeled background positions lacking a complete quad were omitted, no positive positions. This is a source-specific [coordinate test](results/z11.json), not a blanket replacement for the native 20-voxel transform. Sample 17 layers along the inward normal as in [Koenders' published approach](https://github.com/brkzak/Pherc0846B_submission). PHerc0306B uses the supplied reading direction and central 17 layers.

Both training arms used the same 512 crops, fixed V3 stem/encoder, seeds 42 and 93, two passes each (256 AdamW updates, peak learning rate 0.000025), V3-smoothed BCE and a 0.1 squared-logit penalty against frozen V3 to limit drift. Only the supervised mask differs between these two arms. Core supervises 42,431,496 of the 58,564,189 registered targets. No tuning on the new 4,723,025 reference pixels. Single-pass AP is primary; average the two PHerc0306B images equally, then both objects equally. Four-mirror scores average predictions from identity, X, Y and XY flips at four times the model passes. No ensemble across seeds.

| Method | PHerc0306B AP | PHerc0846B AP | Mean AP | FPR at 80% recall | Four-mirror mean AP |
|---|---:|---:|---:|---:|---:|
| Stock V3 | .8996 | .7598 | **.8297** | **10.41%** | **.8324** |
| Registered targets | .8941 | .7571 | .8256 | 10.59% | .8287 |
| Core targets | .8914 | .7571 | .8243 | 10.72% | .8268 |

**Negative primary result.** The label benefit did not carry over to these decoder fine-tunes. Stock four-mirror V3 improved AP on 0306B but reduced it on 0846B. Keep stock V3 as the comparison point. On previous PHerc0841/1447 controls, single-pass mean AP was .7119 stock, .7102 registered and .7102 Core. PHerc0343P remains a seen diagnostic only.

Fixed panels use the highest annotated ink mass on a 64-pixel grid, up to 512×1280 per map. Seed 42 only; common display range from stock V3 within each image. [0306B small](results/core-ec_11_994172024_19_22.png) · [0306B w074](results/core-w074_retraced.png) · [0846B](results/core-z11_hand_strokes_v1.png) · [0841 w00](results/core-20260220213127.png) · [0841 ag896](results/core-20260220214732.png) · [0841 ag405](results/core-20260221022814.png) · [1447 w058](results/core-w058.png) · [1447 w060](results/core-w060.png) · [0343P](results/core-20250511003658.png).

## Reproduction

From the unzipped code directory, after unpacking the data as above. The cache fetches CT from Vesuvius Challenge S3. Training was on one RTX 4070 SUPER, PyTorch 2.15.0 CUDA, BF16 autocast. GPU kernels can vary. The weights alone do not require training data.

```bash
uv run --frozen pack.py hydrate data/release
uv run --frozen controls.py
unzip ../onesheet-weights.zip -d data
for seed in 42 93; do
  uv run --frozen --extra train reader.py predict --seed "$seed"
done
uv run --frozen score.py
```

For fresh training run `uv run --frozen --extra train reader.py train --seed 42` and repeat for 93 **instead of** extracting the weights. For a single native uint8 ZYX 128³ `.npy` cube, run `uv run --frozen --extra train reader.py infer --checkpoint data/experiment/paired-42.pt --cube cube.npy --out probability.npy`. The probability array has the same spatial dimensions. Inference uses a stride-two field with trilinear interpolation.

### Reader V3: reproduction

Use the separate V3 artifact and base download above. `data/v3/crops` holds both matched label arrays, original then corrected; `tiles.json` gives the upper-left native pixel and local array index. The released recipe checks the training and test inputs against the run's SHA-256 manifests. To rebuild the labels from scratch instead, use the native archive and `sources.py` in a fresh tree without `crops`. No full CT volume is required: the loader requests 21-plane native patches for training and 17-plane regions around the controls for inference. Allow about 4 GB for data and caches.

```bash
uv run --frozen v3_data.py test
# Training only; skip to reproduce predictions from the released adapters.
uv run --frozen v3_data.py train
```

Use a separate checkout of [Villa at 47a9c37](https://github.com/ScrollPrize/villa/tree/47a9c37f6f8e99afdab47bb46ad425aa726f5dc0) for the original model builder. No local modifications to Villa are needed.

```bash
git clone --filter=blob:none --no-checkout https://github.com/ScrollPrize/villa data/villa
git -C data/villa sparse-checkout set ink-detection vesuvius/src
git -C data/villa checkout 47a9c37f6f8e99afdab47bb46ad425aa726f5dc0
export PYTHONPATH="$PWD/data/villa/ink-detection:$PWD/data/villa/vesuvius/src"
reader() {
  uv run --frozen --extra train --with timm==1.0.31 --with torchvision==0.29.2 \
    --with einops==0.8.2 --with pynrrd --with aiohttp --with opencv-python-headless \
    --with pyyaml --with tqdm python v3_reader.py "$@"
}
# Optional: rerun training instead of using the four adapters. Overwrites adapters.
for seed in 42 93; do reader train "$seed"; done
reader predict
uv run --frozen v3_score.py
uv run --frozen v3_overlap.py
```

`train` updates two independent decoder/head copies per seed, with one frozen feature computation per input. `predict` evaluates all four plus the unmodified reader, without passing labels into the network. The masks determine which global-grid tiles need evaluating and which pixels count. CUDA is the default; pass `--device cpu` before the command for full-precision CPU runs. Mixed-precision predictions are not bitwise portable. Intermediate maps outside the labeled domain are partial, not complete page reads.

### Core reproduction

Use the same `reader` shell function and base checkpoint above. From the code directory with `onesheet-core.zip` and `onesheet-v3.zip` extracted under `data/`:

```bash
unzip ../onesheet-core-models.zip -d data
uv run --frozen v3_data.py test
uv run --frozen fresh.py
(cd data/consensus/fresh && shasum -a 256 -c ../adapters/fresh.sha256)
# Optional training instead of loading released updates:
# uv run --frozen v3_data.py train
# for seed in 42 93; do reader --core train "$seed"; done
reader --core predict --fresh
reader --core predict
uv run --frozen core_score.py
```

To create an ordinary Villa checkpoint use `uv run --frozen --extra train v3_reader.py merge data/consensus/adapters/core-42.pt data/core-42.pth`. The other adapters have the same format. The test labels are not needed to use the weights. The scorer uses 16-bit probabilities and the same paired within-image resampling as the V3 trial.

### Rebuilding v0.4

Use the full code archive or repository for building. The small Duet kit is for scoring, not rebuilding. For the weights alone use the source steps below, then `uv run --frozen soft.py export` and `uv run --frozen soft.py references`. The latter uses the previous nine reference checks plus three native controls from `selector.py`. `soft.py export` also generates the matched 9B trial (uniform seed 4161227). Do not mix evaluation data into training.

For the reader comparisons, follow the V3 setup above including `reader()`, `v3_data.py base`, `v3_data.py test`, `fresh.py` and the V3 crop archive. Extract `onesheet-duet-models.zip` into `data/`. To retrain instead, unpack `onesheet-soft.zip` into `data/`, run `v3_data.py train`, then `for seed in 42 93; do reader --duet train "$seed"; done`.

```bash
uv run --frozen duet.py
uv run --frozen duet_ct.py
uv run --frozen python -c 'from duet import HOME, PLAN; from sources import fetch; fetch(PLAN["argus_url"], HOME/"argus-v3.pth", PLAN["argus_sha256"])'
reader --duet predict
reader --duet predict --fresh
reader --argus predict
reader --argus predict --fresh
```

For [STOS](https://huggingface.co/scrollprize/stos) and [Lift9 v11a](https://huggingface.co/AndreBurnt/stos-9um-3d-ink) inference, only the pinned `model.py` from Villa `c7de81c` is needed. Download it into an isolated namespace and verify before import. The script checks both checkpoint digests. Neither network gets a supplied mesh. The raw CT cache for these readers uses 458 public 128³ chunks.

```bash
STOS_SRC="$PWD/data/duet/stos-src"
uv run --frozen python -c 'from duet_volume import UPSTREAM, MODEL_SHA, HOME; from sources import fetch; fetch(UPSTREAM, HOME/"stos-src/vesuvius/ink_detection/stos/model.py", MODEL_SHA)'
uv run --frozen duet_volume.py fetch
PYTHONPATH="$STOS_SRC" uv run --frozen --extra train python duet_volume.py predict
uv run --frozen duet_results.py
uv run --frozen duet_fixed.py
uv run --frozen duet_panels.py
uv run --frozen duet_gallery.py
# After building all prior releases too:
uv run --frozen bundle.py
uv run --frozen verify_duet.py
```

Thanks to Billow for discussing sheet-plane smoothing and 9B overlap, Archie and Dr Faust for the peak-gating discussion, and Mohamad Al-zawahreh for emphasizing both-ink recovery. The exact tests here are ours, not reproductions of their private experiments. No collaboration or endorsement implied.

### Original masks and 3D data from source

To rebuild from public sources rather than the data archives, use a clean copy of the code. Allow several GB of disk and network traffic. Use `--count 135` to reproduce the particular sample, not the default exploratory count. Do not mix caches from other counts.

```bash
uv run --frozen sources.py
uv run --frozen blocks.py --count 135
uv run --frozen pairs.py
uv run --frozen audit.py
uv run --frozen quality.py
uv run --frozen registration.py
uv run --frozen canvases.py build
uv run --frozen pack.py export
uv run --frozen verify.py
uv run --frozen references.py
uv run --frozen mask_check.py
# To rebuild Core, first unpack the v3 artifact under data/ for its exact 512-tile manifest.
uv run --frozen v3_data.py train
uv run --frozen core_data.py
uv run --frozen core_export.py
uv run --frozen verify_core.py
uv run --frozen core_gallery.py
uv run --frozen core_check.py
uv run --frozen selector.py fit
uv run --frozen selector.py test
uv run --frozen background.py
```

The original inputs are the public [CT scans and meshes](https://scrollprize.org/data), [Reader v2](https://github.com/DomRusso2/reader-v2) and its source teacher maps. PHerc0841 uses public `20260918` supervision intersected with validation. [PHerc1447](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317) uses Youssef Nader's w058 and w060 labels above 127 inside their certainty masks. PHerc0343P uses Russo's IR reference. No PHerc0841, PHerc1447 or PHerc0343P samples train the six small 3D readers or the OneSheet fine-tunes, **but the public Reader V3 base trained on the PHerc0343P reference surface**. This is not a certification of downstream 3D Ink Prize eligibility. Check all model and teacher lineage against the [current rules](https://scrollprize.org/prizes#3d-ink-detection-prize).

Core's training loader and geometry tables use only the four listed training objects. The experimental mask selector uses separate PHerc0139 human supervision. PHerc1667 is evaluation only for the selector. `fresh.py` uses the public 0846B scan at 9.362 µm and checks its pixel/mesh mapping before scoring. Rebuilding everything from raw data, including the calibration and transfer trials, needs substantial download and scratch space; allow 25 GB plus the training environment. The small artifacts can be used independently.

Code MIT; derived labels, images and weights CC BY-NC 4.0. [Credits and terms](LICENSE). Built with AI assistance, including visual triage. No new papyrological reading is claimed.
