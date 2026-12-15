# OneSheet — registered ink labels and paired surfaces for 8–9 µm CT

OneSheet turns [Domenico Russo’s Reader v2 labels](https://huggingface.co/datasets/domenicor046/reader-v2-labels/tree/112fe71eb71bcd382a793f61bb53ab4b18313b47) into a registered **2D training set** and a spatially split **3D point and pair dataset**. It addresses two different ways a training label can land in the wrong place: a shift along the rendered sheet, and a jump to a nearby sheet. It does not add new manual ink tracings.

**What improved:** registered masks agree better with the reference labels on five native PHerc0139 control windings and a PHerc0343P infrared control. The 3D filter selects more visibly separated pairs in a blinded visual spot check. **What did not:** the small 3D reader did not reduce neighboring-sheet false positives, and the matched Reader V3 trial did not improve reading. Keep unmodified Reader V3 rather than replacing it with these experimental weights.

## Choose an artifact

| File | Use |
|---|---|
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
```

The original inputs are the public [CT scans and meshes](https://scrollprize.org/data), [Reader v2](https://github.com/DomRusso2/reader-v2) and its source teacher maps. PHerc0841 uses public `20260918` supervision intersected with validation. [PHerc1447](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317) uses Youssef Nader's w058 and w060 labels above 127 inside their certainty masks. PHerc0343P uses Russo's IR reference. No PHerc0841, PHerc1447 or PHerc0343P samples train the six small 3D readers or the four OneSheet fine-tunes, **but the public Reader V3 base trained on the PHerc0343P reference surface**. This is not a certification of downstream 3D Ink Prize eligibility. Check all model and teacher lineage against the [current rules](https://scrollprize.org/prizes#3d-ink-detection-prize).

Code MIT; derived labels, images and weights CC BY-NC 4.0. [Credits and terms](LICENSE). Built with AI assistance, including visual triage. No new papyrological reading is claimed.
