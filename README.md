# OneSheet — registered ink labels and paired surfaces for 8–9 µm CT

OneSheet turns [Domenico Russo’s Reader v2 labels](https://huggingface.co/datasets/domenicor046/reader-v2-labels/tree/112fe71eb71bcd382a793f61bb53ab4b18313b47) into a registered **2D training set** and a spatially split **3D point and pair dataset**. It addresses two different ways a training label can land in the wrong place: a shift along the rendered sheet, and a jump to a nearby sheet. It does not add new manual ink tracings.

**What improved:** registered masks agree better with the reference labels on all five native PHerc0139 control windings and an infrared control on PHerc0343P. The 3D filter selects more visibly separated pairs in a blinded visual spot check. **What did not:** our small 3D reader did not reduce false detections on neighboring surfaces. Do not use these weights to claim text.

## Choose an artifact

| File | Use |
|---|---|
| `onesheet-native.zip` | 46 native training canvases with 75,293,199 ink and 543,504,575 background pixel labels. One manifest and lossless class PNGs. Optional conversion to Reader-style Zarr. |
| `onesheet-data.zip` | 1,131,217 training and 225,272 test point targets. STOS manifests and Parquet; 11,311 candidate cross-surface pairs including 7,607 passing a local consistency check. Source, crop and review records. No CT download needed to inspect the coordinates. |
| `onesheet-code.zip` | Builder, checker, reference reader, figures and numeric results. |
| `onesheet-weights.zip` | Six small experimental U-Net checkpoints, with seeds, update counts, training losses and settings in the code. Reproduction, not a recommended reader. |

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
```

The original inputs are the public [CT scans and meshes](https://scrollprize.org/data), [Reader v2](https://github.com/DomRusso2/reader-v2) and its source teacher maps. PHerc0841 uses public `20260918` supervision intersected with validation. [PHerc1447](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317) uses Youssef Nader's w058 and w060 labels above 127 inside their certainty masks. PHerc0343P uses Russo's IR reference. No PHerc0841, PHerc1447 or PHerc0343P samples train the six models. Training uses no 2027 Grand Prize objects; this is not a certification of downstream 3D Ink Prize eligibility. Check all model and teacher lineage against the [current rules](https://scrollprize.org/prizes#3d-ink-detection-prize).

Code MIT; derived labels, images and weights CC BY-NC 4.0. [Credits and terms](LICENSE). Built with AI assistance, including visual triage. No new papyrological reading is claimed.
