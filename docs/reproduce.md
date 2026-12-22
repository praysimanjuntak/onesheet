# Working from source

## Working from a checkout

For inference, start with the [reader ZIP](ink.md#run-fusion-on-ct). **Extracted kits and older tags keep their original flat filenames and commands.** In this checkout, run scripts by filename from the repository root. Keep downloaded inputs under `data/`; results stay in [results/](../results/).

~~~bash
uv run --frozen run.py --help
uv run --frozen run.py fusion.py --help
uv run --frozen --extra test --extra train python -m pytest -q tests
~~~

| Workflow | Code and fixed protocols |
|---|---|
| Run, fit and compare ink readers | [Fusion and Shift](../src/fusion/) · [Bench, Field and CPU portability](../src/bench/) |
| Build paired labels and crops | [Sources and geometry](../src/labels/) · [Reader V3, Core and Duet](../src/readers/) · [Rescue and Halo](../src/rescue/) |
| Train on native 3D data | [Depth and 9B](../src/depth/) · [Matched targets](../src/matched/) · [Gaps and BlankCheck](../src/gaps/) |
| Check or split meshes, test CT links | [Find switches](unwrapping.md#find-sheet-switches) · [Export patches](unwrapping.md#export-fitting-patches) · [Whole-patch evidence](unwrapping.md#whole-patch-comparison) · [Apply cuts](unwrapping.md#apply-edge-cuts) · [Replay strips](unwrapping.md#replay-supported-ink-paths) |
| Sample a finished spiral fit | [CPU transform and mesh export](unwrapping.md#sample-a-fitted-spiral-on-cpu) · [Performance and limits](unwrapping.md#cpu-spiral-comparison) |
| Rebuild downloads or check a change | [Release builders](../src/release/) · [Tests](../tests/) |

When following an older source recipe on this branch, insert `run.py` immediately before the script filename. For example, use `uv run --frozen run.py field_bundle.py chip` once its input data are present. Do not add it to commands run **inside a downloaded kit**.

## Reproduction

### Gap training (v0.7)

To regenerate the raw targets use a clean [v0.7 checkout](https://github.com/praysimanjuntak/onesheet/tree/v0.7.0) with [v0.4 source anchors](https://github.com/praysimanjuntak/onesheet/releases/download/v0.4.0/onesheet-data.zip) and the [v0.6 matched kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.6.0/onesheet-matched-3d.zip). The [v0.4 Duet ZIP](https://github.com/praysimanjuntak/onesheet/releases/download/v0.4.0/onesheet-duet.zip) provides the original input manifests for scoring.

```bash
unzip ../onesheet-data.zip -d data
unzip ../onesheet-matched-3d.zip 'onesheet-matched-3d/data/matched/points.npz' -d data/v06
mkdir -p data/matched
cp data/v06/onesheet-matched-3d/data/matched/points.npz data/matched/
unzip ../onesheet-duet.zip 'onesheet/data/duet/pack/*' 'onesheet/data/duet/*-volume.json' -d data/v04
cp -R data/v04/onesheet/data/duet data/
uv run --frozen gap_data.py train
uv run --frozen gap_data.py build
uv run --frozen gap_panels.py examples
uv run --frozen gap_stos.py
```

For the full consumer proof, use [Flywheel 2f29a5a](https://github.com/VividhDesign/vesuvius-flywheel/tree/2f29a5aef5c02f7e8a62461e997ad97f1f950d03) with unmodified firewall and registry: `PYTHONPATH=/path/to/vesuvius-flywheel/src uv run --frozen gap_stos.py --flywheel`. Follow the [training and prediction commands](training.md#reproduce-a-run) above and run `uv run --frozen gap_bundle.py` to build both archives.

### Matched 3D (v0.6)

For the **training data rebuild** use the [v0.6 source](https://github.com/praysimanjuntak/onesheet/tree/v0.6.0) and the original [v0.4 archives](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.4.0). The simpler commands in the matched kit skip the original teacher download. Hold out the six extra 9B sites even when training on all four objects.

```bash
unzip ../onesheet-data.zip -d data
unzip ../onesheet-native.zip -d data
uv run --frozen sources.py
uv run --frozen matched_labels.py
uv run --frozen matched_ct.py train
```

`matched_ct.py train` consumes 327 verified blocks (654 MiB transfer). To regenerate the evaluation arrays directly from the scan instead of using `matched_offline.py unpack`, put the v0.4 Duet `pack` in `data/duet/pack/` and run `uv run --frozen matched_ct.py 0841` and `uv run --frozen matched_ct.py 1447` (306 verified blocks, 612 MiB transfer). `uv run --frozen matched_offline.py pack` writes the compact input streams. The panel grid selects the 128×128 cell with the most queried points on each surface, before inspecting predictions. It does not interpolate unqueried areas.

Run `uv run --frozen matched_stos.py` for both Parquet files and the coordinate manifest. For rasterizer checks and `results/matched-consumer.json` use `PYTHONPATH=/path/to/vesuvius-flywheel/src uv run --frozen matched_stos.py --flywheel` at [Flywheel 2f29a5a](https://github.com/VividhDesign/vesuvius-flywheel/tree/2f29a5aef5c02f7e8a62461e997ad97f1f950d03) with its original firewall and registry. Run the train/predict/score/panel commands above. After all steps, `uv run --frozen matched_bundle.py` assembles the two ZIPs.

### Native targets and signed profiles (v0.5)

Use a clean [source checkout](https://github.com/praysimanjuntak/onesheet/tree/v0.5.0). The following rebuilds the four new archives using `onesheet-data.zip` and `onesheet-soft.zip` from v0.4, plus the v0.4 `onesheet-duet.zip` query pack. Skip the CT download steps if only replaying the standalone profile kits.

```bash
unzip ../onesheet-data.zip -d data
unzip ../onesheet-soft.zip -d data
unzip ../onesheet-duet.zip 'onesheet/data/duet/pack/*' -d data/v04
cp -R data/v04/onesheet/data/duet/pack data/duet/
uv run --frozen depth_rays.py               # 405 verified CT cubes, 810 MiB transferred
uv run --frozen depth_data.py
uv run --frozen verify_depth.py
uv run --frozen depth_score.py
uv run --frozen depth_external.py
uv run --frozen depth_duet.py
uv run --frozen depth_figure.py
uv run --frozen depth_bundle.py
```

For the consumer check use [Flywheel 2f29a5a](https://github.com/VividhDesign/vesuvius-flywheel/tree/2f29a5aef5c02f7e8a62461e997ad97f1f950d03) with its unmodified registry and `PYTHONPATH=/path/to/vesuvius-flywheel/src uv run --frozen verify_depth.py --flywheel`. To reproduce the additional eight-view test, first prepare `v3_data.py test` and `fresh.py` as below, then run `uv run --frozen depth_score.py --transfer`. It uses only layer 8 and fixed offsets, decreasing layer number toward positive depth. No teacher or reference-driven center search.

### Original paired 3D reader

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

To rebuild from public sources rather than the data archives, use a clean checkout of this branch. Allow several GB of disk and network traffic. Use `--count 135` to reproduce the particular sample, not the default exploratory count. Do not mix caches from other counts.

```bash
uv run --frozen run.py sources.py
uv run --frozen run.py blocks.py --count 135
uv run --frozen run.py pairs.py
uv run --frozen run.py audit.py
uv run --frozen run.py quality.py
uv run --frozen run.py registration.py
uv run --frozen run.py canvases.py build
uv run --frozen run.py pack.py export
uv run --frozen run.py verify.py
uv run --frozen run.py references.py
uv run --frozen run.py mask_check.py
# To rebuild Core, first unpack the v3 artifact under data/ for its exact 512-tile manifest.
uv run --frozen run.py v3_data.py train
uv run --frozen run.py core_data.py
uv run --frozen run.py core_export.py
uv run --frozen run.py verify_core.py
uv run --frozen run.py core_gallery.py
uv run --frozen run.py core_check.py
uv run --frozen run.py selector.py fit
uv run --frozen run.py selector.py test
uv run --frozen run.py background.py
```

The original inputs are the public [CT scans and meshes](https://scrollprize.org/data), [Reader v2](https://github.com/DomRusso2/reader-v2) and its source teacher maps. PHerc0841 uses public `20260918` supervision intersected with validation. [PHerc1447](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317) uses Youssef Nader's w058 and w060 labels above 127 inside their certainty masks. PHerc0343P uses Russo's IR reference. No PHerc0841, PHerc1447 or PHerc0343P samples train the six small 3D readers or the OneSheet fine-tunes, **but the public Reader V3 base trained on the PHerc0343P reference surface**. This is not a certification of downstream 3D Ink Prize eligibility. Check all model and teacher lineage against the [current rules](https://scrollprize.org/prizes#3d-ink-detection-prize).

Core's training loader and geometry tables use only the four listed training objects. The experimental mask selector uses separate PHerc0139 human supervision. PHerc1667 is evaluation only for the selector. `fresh.py` uses the public 0846B scan at 9.362 µm and checks its pixel/mesh mapping before scoring. Rebuilding everything from raw data, including the calibration and transfer trials, needs substantial download and scratch space; allow 25 GB plus the training environment. The small artifacts can be used independently.

Code MIT; derived labels, images and weights CC BY-NC 4.0. [Credits and terms](../LICENSE). No new papyrological reading is claimed.
