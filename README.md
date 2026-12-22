# OneSheet — ink training data and winding constraints

**v0.15.1 · Find where a Paris 4 mesh jumps to another sheet.** [Check your mesh](#find-sheet-switches) · [Markers for 237 public meshes](https://github.com/praysimanjuntak/onesheet/releases/download/v0.15.1/onesheet-switches-strict.json) · [How well it works](#how-well-it-finds-switches) · [Downloads and SHA-256](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.15.1)

OneSheet now finds about half of the known switches instead of a third. On 162 meshes it was never tuned on, it found **77 of 156** at 0.49 false alarms per 100 mm. The v0.11 detector, loosened to the same false-alarm rate, found **51**. On 587 cm² of human-reviewed surface, where every marker counts as false, it raised **271 markers instead of 416**. It still misses two thirds of the gradual switches.

**v0.14 · Test Rectina or run it on your own CPU.** [Download the counts and reader](https://github.com/praysimanjuntak/onesheet/releases/download/v0.14.0/onesheet-rectina.zip) · [Compare M4, M5 and M6](#rectina-score-tables) · [Check position](#reader-placement-control) · [Timings and reproduction](#rebuild-the-cpu-comparison)

**The faster format depends on your CPU.** One warm M6 tile: on our i7-14700, FP32 took **424 ms** against **1,073 ms** for Lite INT8. On our Apple M2 it was the other way round, **954 ms** against **729 ms**. INT8 is smaller on both. In the separate matched comparison, an M6 target of 4% false alarms set on other scrolls gave **0.56–22.14%** across held-out views. Use the per-view counts to check a threshold before trusting it.

**v0.13.1 · Sample a finished spiral fit on CPU.** [No-checkout ZIP](https://github.com/praysimanjuntak/onesheet/releases/download/v0.13.1/onesheet-spiral.zip) · [Use your own fit](#sample-a-fitted-spiral-on-cpu) · [Timings, CT and controls](#cpu-spiral-comparison) · [Release and checksum](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.13.1)

On six PHerc0332 checkpoints the same coordinate transforms ran **4.43× faster into spiral space and 4.41× faster back to the surface** on one Apple M2 thread. This speeds up queries, not fitting. Export a native tifxyz patch using 318 MB of a 2.27 GB FR20 checkpoint, or use the two-file accelerator with an existing Villa model.

**v0.12 · Split Paris 4 meshes into candidate fitting patches.** [Offline mask index](https://github.com/praysimanjuntak/onesheet/releases/download/v0.12.0/onesheet-pieces.html) · [tifxyz kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.12.0/onesheet-pieces.zip) · [Export a patch](#export-fitting-patches) · [CT and controls](#whole-patch-comparison) · [Checksums](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.12.0)

A trace can jump onto a neighbouring sheet and still look connected. OneSheet crops each proposed piece into a separate tifxyz folder. On **796 additional meshes**, it blocked 27.8% of the conflicting short links we could check versus 16.8% with a simple cutoff at similar area. Most conflicts remained. These are **review candidates**, not verified sheets or an improved spiral fit.

**v0.11 · Edge cuts and ink paths.** *For finding switches, use v0.15 above.* [237 mesh score maps](https://github.com/praysimanjuntak/onesheet/releases/download/v0.11.0/onesheet-cuts.zip) · [150 ink paths with CT replay](https://github.com/praysimanjuntak/onesheet/releases/download/v0.11.0/onesheet-strokes.zip) · [Results and limits](#winding-evidence-and-limits) · [Downloads and SHA-256](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.11.0)

On the 162 patches added to SwitchBench-natural v1, OneSheet put an alarm near **50 of 156** known switches, versus **33** for sheetfit. The advantage came from abrupt jumps. This was a follow-up after seeing aggregate scores. Only 267/1,159 labelled transitions were cut on the full set (126/746 on the added subset). All labelled transitions were cut in 8/213 events. [Apply the cuts](#apply-edge-cuts) to generate new VC3D strips without changing your mesh.

**v0.10 · Train an ink reader blend or run it on CT.** [Run on CPU](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-reader.zip) · [Training pairs](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-fusion.zip) · [Score all four scrolls](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-field.zip) · [All downloads and SHA-256](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.10.0)

On all eight evaluation windows, fitting the five reader weights on a different scroll improved average precision over simply averaging those same readers. At 256px the two-scan fit reduced the equal-scroll false-positive rate from **20.23% to 18.22%** at 80% recall. It costs five reader passes. It did **not** beat the single-scan fit on mean AP or stock Argus everywhere. [Run on your own CT](#run-fusion-on-ct) · [Both fits, stronger 384px controls and losses](#fusion-transfer).

**CPU export check:** [Try one chip](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-chip.zip) · [Compare Intel and Apple](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-portable.zip) · [All full windows](#field-full-window-replay). [Archie's vesuvius-lite now uses OneSheet](https://github.com/archie-fox/vesuvius-lite/blob/v0.6.0/vesuvius_lite/bench.py#L47-L58). His DynConv fix narrowed the mean absolute AP gap from FP32 by 81% on the four-scroll test. This measures fidelity to FP32, not an 81% improvement in ink detection.

## Working from a checkout

For inference, start with the [reader ZIP](#run-fusion-on-ct). **Extracted kits and older tags keep their original flat filenames and commands.** In this checkout, run scripts by filename from the repository root. Keep downloaded inputs under `data/`; results stay in [results/](results/).

~~~bash
uv run --frozen run.py --help
uv run --frozen run.py fusion.py --help
uv run --frozen --extra test --extra train python -m pytest -q tests
~~~

| Workflow | Code and fixed protocols |
|---|---|
| Run, fit and compare ink readers | [Fusion and Shift](src/fusion/) · [Bench, Field and CPU portability](src/bench/) |
| Build paired labels and crops | [Sources and geometry](src/labels/) · [Reader V3, Core and Duet](src/readers/) · [Rescue and Halo](src/rescue/) |
| Train on native 3D data | [Depth and 9B](src/depth/) · [Matched targets](src/matched/) · [Gaps and BlankCheck](src/gaps/) |
| Check or split meshes, test CT links | [Find switches](#find-sheet-switches) · [Export patches](#export-fitting-patches) · [Whole-patch evidence](#whole-patch-comparison) · [Apply cuts](#apply-edge-cuts) · [Replay strips](#replay-supported-ink-paths) |
| Sample a finished spiral fit | [CPU transform and mesh export](#sample-a-fitted-spiral-on-cpu) · [Performance and limits](#cpu-spiral-comparison) |
| Rebuild downloads or check a change | [Release builders](src/release/) · [Tests](tests/) |

When following an older source recipe on this branch, insert `run.py` immediately before the script filename. For example, use `uv run --frozen run.py field_bundle.py chip` once its input data are present. Do not add it to commands run **inside a downloaded kit**.

**v0.9 · Compare ink readers on the same CT.** [Bench Mini](https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-bench-mini.zip) · [Full benchmark](https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-bench.zip) · [Halo training data](https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-halo.zip) · [All adapters and replay](https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-halo-reader.zip) · [Checksums](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.9.0)

**[FP32 vs INT8 on identical inputs](#fp32-and-int8-pairs)** · [Download all 40 pairs](https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-bench-pairs.zip). On one crop, two maps correlated at 0.9884 but differed by 4,004 false positives at matched recall. The mean change was much smaller. Inspect the errors and reproduce the comparison with NumPy.

Start with [eight 256px chips and five CPU readers](#bench-mini). For a real comparison, [score your own maps](#bench-full) on **15,679,236 annotated positions across four scrolls**, no PyTorch or checkpoint required. Keep these evaluation data out of training. [Halo](#halo-training-data) adds real 384px context on a separate scroll. [Our matched trial](#halo-reader-v3-trial) found a small benefit from filtering V4 labels over uncertainty, but neither seed established a replacement for stock Reader V3.

**Try Rescue without setup:** [Offline viewer · 6 MB](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-rescue.html) · [Six training crops · 1.8 MB](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-rescue-sample.npz) · [Sample code](#try-six-training-crops)

**v0.8 · [Rescue native targets (24 MB)](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-rescue-targets.zip) · [Complete CT kit (608 MB)](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-rescue.zip) · [Reader V4 comparison](#which-v4-labels-should-you-ignore) · [Downloads and SHA-256](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.8.0)**

Train on 1,187 public PHerc0814 CT crops with paired V4 targets. At the same local ink and blank counts, the finer scan identified **38,512 more wrong V4 labels** than V4 uncertainty on 296 annotated crops of two other scrolls. This is a comparison of labels against public annotations, **not** an improved reader checkpoint.

**[Reader V3 downstream test](#reader-v3-paired-transfer)** · [Adapters, references and offline replay](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-rescue-reader.zip) · [SHA-256](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-rescue-reader.zip.sha256). Filtering beat the matched uncertainty fine-tune on AP in seven of eight public views. Neither fine-tune beat stock consistently. Keep stock as the baseline.

[Start with the paired V4 masks](#start-with-the-paired-v4-masks) · [Native Zarr and STOS](#rescue-training-targets) · [PHerc0500P2 NPZ](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-0500p2.zip) · [PHerc0814 NPZ](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-0814.zip) · [BlankCheck](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-blankcheck.zip)

**v0.7 · [CT-checked gap training](https://github.com/praysimanjuntak/onesheet/releases/download/v0.7.0/onesheet-gaps.zip) · [Four matched STOS arms](https://github.com/praysimanjuntak/onesheet/releases/download/v0.7.0/onesheet-gap-stos.zip) · [Filter your own offsets](#screen-existing-offset-negatives) · [Transfer results](#four-arm-3d-transfer-test)**

How do you add negative labels near an ink stroke without declaring another sheet blank? Compare blind offsets and two CT-checked alternatives in the same small CT regions at the same signed distances. All use the same 1,056,347 base labels. Each extra treatment adds 21,375 candidate negatives. The [1,308 Flywheel checks](results/gap-consumer.json) verify target alignment, not model accuracy. **Result:** near-ink negatives helped AP on PHerc0841 but hurt PHerc1447. They are experimental, not a recommended replacement.

**v0.6 · [Train on 82,411 native 3D patches](https://github.com/praysimanjuntak/onesheet/releases/download/v0.6.0/onesheet-matched-3d.zip) · [SHA-256](https://github.com/praysimanjuntak/onesheet/releases/download/v0.6.0/onesheet-matched-3d.zip.sha256) · [Paired targets and results](#native-3d-matched-training)**

Train with either label on exactly the same voxels. The kit pairs original and registered Reader v2 targets at 1,056,349 positions, includes a sample of raw CT patches and four fitted models, and lets you test them on two other scrolls without downloading scans. These are reused public positions, not new hand annotations. [Just the paired STOS files](#matched-stos-targets).

**What worked:** on [nine reference views](results/core-check.json), registration reduced label disagreements from 1,058,444 to 1,001,616 on the same 9,712,750 pixels. **What didn't:** the small 3D model trained on registered targets did not improve on both scrolls. Use the kit for training and controlled comparisons, not as a replacement reader.

**v0.5 · [Train on 1,131,217 CT profiles](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/onesheet-rays.zip) · [Native STOS for Flywheel](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/onesheet-native-stos.zip) · [Paired evaluation profiles](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/onesheet-rays-duet.zip) · [Depth experiment](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/onesheet-depth.zip) · [Hashes](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/SHA256SUMS)**

The new profile data let you train a small ink classifier on CPU without fetching any scan. The native target pack lets you train a 3D reader on the corresponding CT cubes. These are **new representations, not additional manual annotations**. The depth experiment did not establish a better reader. Keep Soft at its original position for general use. The original 9B experiment is unchanged.

**Train:** [46 weighted masks and 950,153 STOS targets](https://github.com/praysimanjuntak/onesheet/releases/download/v0.4.0/onesheet-soft.zip) · [Matched PHerc0009B experiment](https://github.com/praysimanjuntak/onesheet/releases/download/v0.4.0/onesheet-9b.zip)  
**Compare:** [Offline visual explorer](https://github.com/praysimanjuntak/onesheet/releases/download/v0.4.0/onesheet-duet.html) · [CPU scoring kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.4.0/onesheet-duet.zip) · [All downloads and hashes](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.4.0)

An ink detector can score better by erasing strokes. OneSheet v0.4 lets you give uncertain edges less weight instead of discarding them, and check whether a method that reduces false positives on one surface also erases ink on the other.

**Soft** retains the full 618.8M-pixel support of Native. On 12 reference views it assigned 18.1% less weight to incorrect labels than uniform weighting with the same class budgets. It retained 2.1× as much correct narrow-stroke weight as the harder Core interior filter, at lower precision. **These are label results.** The two-seed decoder experiment did not beat unmodified Reader V3.

**Duet** pairs 207,417 nearby, separately annotated locations on PHerc0841 and PHerc1447. On PHerc0841, switching from Reader V3 to Argus V3 at 80% recall reduced blank-neighbor errors from 7.47% to 6.67%, but recovery of **both** inked points fell from 64.41% to 52.55%. On PHerc1447 the tradeoff reversed. These are not 207,417 independent letters or confirmed consecutive wraps.

![Paired reference crops, native CT and two surface readers](results/duet.png)

## Rectina score tables

[Download OneSheet Rectina](https://github.com/praysimanjuntak/onesheet/releases/download/v0.14.0/onesheet-rectina.zip) · [Checksums](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.14.0) · [Fixed export protocol](https://github.com/praysimanjuntak/onesheet/blob/a10b44fb2a19dabdf539f631b7c9ea5aa21e9108/src/bench/rectina_protocol.json)

In the extracted kit, reproduce the score comparison or choose a different recall. No model, CT download or GPU needed. The second command reproduces AP, ROC AUC and FPR at 80% recall before printing the requested rates. The third writes the local and held-scroll tables.

~~~bash
shasum -a 256 -c SHA256SUMS
uv run --no-project --with numpy python rectina_counts.py --recall .90
uv run --no-project --with numpy python rectina_counts.py --budgets
~~~

![Matched reader error rates and the separate Lite export comparison](results/rectina.png)

**Export fidelity.** In response to [Archie Fox](https://discord.com/channels/1079907749569237093/1583629269102497884/1584936716337291374), I compared [vesuvius-lite v0.8.0](https://github.com/archie-fox/vesuvius-lite/releases/tag/v0.8.0) against each original [Giovanni Pellerano checkpoint](https://huggingface.co/evilaliv3/rectina/tree/237afe255f8bc31ba10c8e8b2f751cba47ba4b70). Both run on ONNX Runtime CPU with identical, supplied-order CT, 17 planes, native tile size, 75% stride, terminal edge alignment, robust MAD and Hann blending. No TTA, antiflood or fitted calibrator. Unlike Mini, use **all eight full windows**, not just eight 256px crops. Equal views within scroll, then equal scrolls. Absolute differences are taken before averaging.

| Reader | Tiles | AP FP32 → INT8 | Mean absolute AP gap | Outside Mini context: sites / AP gap |
|---|---:|---:|---:|---:|
| M4 · 256 | 718 | .77281 → .77235 | .00086 | 14,373,501 / .00080 |
| M5 · 128 | 2,314 | .73927 → .73944 | .00060 | 14,686,254 / .00179 |
| M6 · 384 | 405 | .78273 → .78224 | .00097 | 13,366,051 / .00108 |

AP fell on 12/24 full pairs. M6 on PHerc0846B lost the most (.75983 → .75736; **2,804 additional false positives at 563,121 true positives**). On PHerc1447 w058, M6 added 10,651 false positives at the FP32 threshold but removed 2,165 at matched recall. Outside Mini, remove all positions covered by any tile touching the original chip. This leaves no ec view at 256 or 384; M5 retains 23,074 sites there and loses .00999 AP. A small mean is not a guarantee on a new patch. [Per-view rows](results/rectina.csv) include unrounded counts and fixed thresholds separately from the rounded ranking metrics.

**Choosing an operating point.** Following [Victoria De Vore's question about false alarms](https://discord.com/channels/1079907749569237093/1572127032295432304/1577075319351943219), these are the fractions of reference ink recovered at each cap on labelled non-ink. First three rows use the settings above. Last two use the same 825 tiles, 384px / stride 192. All FP32. Reference non-ink on annotated segments is not guaranteed blank papyrus; we did not test PHerc1218 here.

| Reader | 1% | 2% | 4% | 8% |
|---|---:|---:|---:|---:|
| M4 native | 34.25% | 43.53% | 53.92% | 66.59% |
| M5 native | 30.51% | 39.62% | 49.97% | 61.76% |
| M6 native | 34.98% | 44.60% | 57.35% | 70.03% |
| Reader V3 matched | 34.27% | 44.94% | 54.69% | 66.27% |
| M6 matched | 35.16% | 45.66% | 58.12% | 70.09% |

These thresholds use each view's own labels. **Do not transfer them blindly.** As a follow-up, choose the most permissive 16-bit threshold satisfying the mean cap on the other three scrolls, then apply it unchanged. At a nominal 4% for matched M6, the held-out FPR averaged 6.90% and ranged from 0.56% on w060 to 22.14% on ec. On 0846B only 1.06% of non-ink lit up, but recall fell from 63.41% to 28.38%. [Every fold and threshold](results/rectina-budgets.csv).

**Marking a fixed share of each view isn't reliable either.** It needs no labels, so we [fixed a pass mark first](https://github.com/praysimanjuntak/onesheet/blob/fc1f328ee430599c2ef6c56180241035e1b1b2ff/src/bench/share_protocol.json): learn the share on the other three scrolls, then miss the 4% target by at most 2× typically and 3× at worst. It typically missed by less than a fixed threshold (2.0–2.4× vs 3.3–3.9×) but failed on all three tests, with worst cases of 3.9× to 16×. [Every view](results/share.json). Set the operating point on the surface you are reading.

In the ZIP, `results/rectina-counts.npz` maps `model/subset/sid` to uint32 counts [FP32 or DynConv, non-ink or ink, score 0…65535]. The two `placement-*.npz` files map each sid to [class, score] for the matched FP32 readers. Keep ties intact. Counts support new thresholds and reweighting, not pixel correspondences, ensembles or spatial exclusions. Evaluation only, no spatial ink maps. MIT code, CC BY-NC 4.0 data. See [credits and terms](LICENSE).

## Reader placement control

On [the fixed 384px grid](https://github.com/praysimanjuntak/onesheet/blob/22c46f9d59a640b94bece15e33df2389e9c2ee0b/src/bench/placement_protocol.json), M6 reduced the non-ink FPR at ≥80% recall versus Domenico Russo's Reader V3 on 7/8 windows (19.99% → 17.23% equal-scroll; the loss is 0841 view 20260221022814). AP improved in six views, .77081 → .78382 overall. PHerc0306B: 8.46% → 4.90% FPR. PHerc0846B: 12.36% → 9.55%, but AP slipped .75979 → .75940. Historical [v0.10 Argus V3](https://github.com/praysimanjuntak/onesheet/blob/v0.10.0/results/fusion-native.json) gave .78347 AP / 17.16% FPR with a different backend. Not a new leaderboard. These are public references; the four test scrolls are absent from the [M6 card's training list](https://huggingface.co/evilaliv3/rectina/blob/237afe255f8bc31ba10c8e8b2f751cba47ba4b70/m6/README.md), not a guarantee of blindness.

**Would M6 find anything both M4 and V3 miss?** On 0846B z11, a supplementary repeat at identical 384px inputs (non-native for M4) put each reader at ≤1% FPR. M6 alone recovered fewer ink pixels than V3 (193,058 vs 228,427). But M6 added 13,273 labelled ink and 4,925 labelled non-ink pixels neither other reader called. At 4% those additions were 11,409 and 19,446. A union increases the false-alarm budget. [All counts](results/placement-overlap.json).

**Is the old 7px registration error visible in predictions?** [Giovanni's observation](https://discord.com/channels/1079907749569237093/1584692989471756418/1584931315843600415) concerns [Villa #2243](https://github.com/ScrollPrize/villa/issues/2243). On 56 matched tiles outside Mini, we rotated the input 180° in plane, undid the rotation on the output, and measured half the displacement by normalized correlation. This isolates a component tied to the image axes. No reference label supplied the alignment. The small ec window had no eligible tile.

| Estimate, positive down/right | Row px | Column px |
|---|---:|---:|
| Reader V3 half-displacement | +1.95 | +1.98 |
| M6 half-displacement | −0.004 | +0.03 |
| Direct upright V3 relative to M6 | +1.53 | +2.30 |

Medians within views, then means within and across scrolls. Opposite planted ±7px offsets were recovered within 0.043px per aggregate axis. Individual tiles vary: 16/56 V3 and 1/56 M6 estimates reached 4px on at least one axis. [Individual measurements](results/placement.csv) · [Controls and grouped results](results/placement.json). This does **not** establish absolute position, detect errors that turn with the sheet, or isolate a training effect. Don't translate maps based on this table.

The V3 direction matches [the label error](https://github.com/ScrollPrize/villa/issues/2243): a plain resize draws labels about 7.4px too far down and right, and V3's bias is about a quarter of that. Giovanni [placed his own labels with the offset corrected](https://github.com/ScrollPrize/villa/issues/2243#issuecomment-6541244201), which fits M6 showing none. Neither proves the cause. **Moving V3's maps back by 2px was not confirmed** by reference masks in a [test fixed in advance](https://github.com/praysimanjuntak/onesheet/blob/20c617c688519c16440f08956effd606c3aa2f88/src/bench/align_protocol.json): mean AP +.0005 (95% interval −.0008 to +.0026), better on 0841 and 0846B, no gain on 1447, worse on 0306B. [Every view and control move](results/align.csv). The plan also listed a descriptive table of every move from −8 to 8 px. I did not run it. The earlier [mask corrections](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.1.0) concern labels, not a shift to apply to predictions.

## Rebuild the CPU comparison

**Use your own surface stack.** Inside the extracted kit, give the reader a NumPy uint8 array [17,H,W] in surface-normal order, both sides ≥384 for M6, ≥256 for M4 or ≥128 for M5. This produces a new float32 [H,W] score map, not calibrated probabilities. Avoid existing output paths. No upload. The first export downloads the pinned MIT Lite model definition and original checkpoint, verifies their hashes and checks the CPU graph against PyTorch. PyTorch and ONNX are needed for export. Only byte-identical exports are cached, under `data/rectina`.

~~~bash
uv run --frozen --extra train --with onnx==1.23.2 --with onnxruntime==1.32.0 python rectina_reader.py stack.npy scores.npy --model m6
~~~

**FP32 was faster on our i7, INT8 on our Apple M2.** The reader above runs FP32, so on Apple silicon use [vesuvius-lite](https://github.com/archie-fox/vesuvius-lite)'s INT8 instead. Warm milliseconds from an in-memory tile through logits, four threads, ORT 1.32.0. Both hosts ran the same graph files, matched by hash. The stock Lite column uses the original percentile routine. The histogram column uses the same p1/p99 robust MAD via a 256-entry table. The FP32 graph is a local fixed-size export, INT8 the published graph (dynamic for M5/M6). This compares deployment paths, not the isolated cost of quantization.

| CPU | Reader | INT8 Lite | INT8 histogram | FP32 Lite | FP32 histogram |
|---|---|---:|---:|---:|---:|
| Intel i7-14700 | M4 | 510.5 | 490.1 | 206.1 | 186.4 |
| | M5 | 126.6 | 121.3 | 50.8 | 45.3 |
| | M6 | 1,073.4 | 1,016.4 | 477.7 | 424.1 |
| Apple M2 | M4 | 431.0 | 304.9 | 480.0 | 475.6 |
| | M5 | 81.7 | 80.8 | 112.5 | 108.1 |
| | M6 | 728.8 | 638.3 | 945.4 | 953.7 |

One middle eligible tile per view, two timed runs per arm in rotating and reversed order, median of eight within-view means. On the i7, FP32 was faster on all 24 inputs. M6 switching precision alone: 2.24× median paired speed ratio, plus 1.13× for histogram normalization on FP32. On the M2, INT8 was faster on 22 of 24 with the same normalization, by a median 1.3× for M5 and M6. That Mac was running other work and its repeats differed by 1.1–1.5×, so trust the direction more than the ratio. The raw [i7](results/lite-tile.json) and [M2](results/lite-tile-m2.json) pairs include process CPU-seconds per nominal output megapixel (stride² per tile), not wall time per physical cm². No model loading, export, I/O, sigmoid or stitching in these times.

The histogram method has [prior art in Villa by LynnHenry](https://github.com/ScrollPrize/villa/pull/2521). This NumPy implementation is for **nonempty uint8, default robust MAD only**. Every one of 3,437 inputs matched Lite bit-for-bit, including the scale fallback where applicable. Median normalization time alone fell from 55.08 to 7.84 ms at 384px. For other dtypes or parameters keep Lite's original routine. All timed outputs matched their own precision's baseline exactly. Cold and cached predictions on the complete 512px ec view matched all 109,703 scored positions for each reader.

**Optional full rerun.** In a disposable copy (rewrites results), put [Bench full](https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-bench.zip)'s `data/bench/{ct,labels}` under this kit's `data/bench/`. The commands download checksum-pinned Lite modules, weights and exports; no third-party weights bundled. In a source checkout insert `run.py` before the script name.

~~~bash
cpu() { uv run --frozen --extra train --with onnx==1.23.2 --with onnxruntime==1.32.0 python "$@"; }
for m in m4 m5 m6; do cpu rectina.py "$m" --threads 4; done
cpu rectina.py replay
cpu rectina_counts.py --build
for m in m6 reader_v3; do cpu placement.py "$m" --threads 4; done
cpu placement.py replay
cpu placement.py overlap --threads 4
cpu rectina_counts.py --budgets
cpu lite_tile.py results/lite-tile-mine.json
~~~

## Sample a fitted spiral on CPU

Use a finished fit to map scan coordinates into spiral space, or sample the spiral back into a mesh. No refit, GPU, object store or CT needed for the mesh. This is not flattening or ink inference.

**Try an actual surface.** Extract the [CPU kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.13.1/onesheet-spiral.zip) and run from its folder. Python 3.13, uv and a C++17 compiler named `c++` are required. The ZIP includes the necessary unmodified [Villa modules](https://github.com/ScrollPrize/villa/tree/0bddf2757ea1e97572e86d06d448d8e4a7e207b3/spiral-fitting) and their MIT notice. No separate Villa clone. The first run also installs Python dependencies including PyTorch (these can be large, especially on Linux).

~~~bash
uv run --frozen --extra train --with pyro-ppl --with einops spiral_slice.py fr20 1 w50.tifxyz
~~~

Open the new `w50.tifxyz` against **PHerc0332, 20251211183505, level 2**, not level 0. One winding in raw spiral order, 20-voxel spacing, 9.596 µm voxels. The defaults are winding 50, 16 rows starting at **spiral** z 2890. Change with `--winding 1..62`, `--z`, `--rows`; pick a fresh folder. `main` = MSEM6, `wc21` and `fr20` select the team's three published fit families; the second argument selects seed 1 or 2. These are **not** NTW or newly trained models.

The reader contacts the [team's data server](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/) under [its terms](https://dl.ash2txt.org/LICENSE.txt) on every run. It requests one continuous HTTP byte range directly into the ten tensors, plus the small axis file if not cached. It checks the exact response range, length, SHA-256 of the axis and Villa's named model-state SHA-256. It never deserializes remote pickle. The range plan and anticlockwise frame are specific to these six files; **do not swap in another URL**.

**Use your own fit.** Put only `fast_spiral.py` and `spiral_flow.cpp` together on the Python path of your existing Villa environment. Use an already loaded, static CPU float32 `SpiralAndTransform` with `bspline_cylindrical` flow. The model retains its own axis, direction (CW or ACW), bounds, gap expansion, stages and RK4 step count. No global patching. Keep its parameters fixed while the transform is alive.

~~~python
import torch
from fast_spiral import fast_transform

with torch.inference_mode():
    transform = fast_transform(model.eval())
    spiral_zyx = transform(scan_zyx)       # CPU float32 N x 3, fit coordinates
    surface_zyx = transform.inv(grid_zyx)  # spiral grid back to the scan
~~~

The native loop fuses both ragged cylindrical lattices and all RK4 stages for one point at a time, avoiding a batch of 64 neighbours per lattice per stage. It compiles in a private temporary directory once per process. Reuse the transform. From v0.13.1, batches of at least 1,024 points use up to `torch.get_num_threads()` workers, with at least 512 points per worker. Set `torch.set_num_threads(1)` for serial sampling or when parallelizing over fits. It does not implement gradients, other flow types, baked epoch chains or a GPU path. Use stock Villa for official scoring. In the checkout rather than the kit, set `PYTHONPATH` to the pinned Villa `spiral-fitting` directory and insert `run.py` before the script name.

## CPU spiral comparison

**v0.13.1 multicore check.** On the same Apple M2 with four PyTorch threads, mapping 3,072 points took **63.3 → 38.1 ms** into spiral space and **63.4 → 36.9 ms** back to the surface versus v0.13.0. Returned coordinates were bit-identical to v0.13.0 in both directions for this input. This is one warm MSEM6 seed-1 check under load, not a six-fit result. Five alternating-order repeats on the winding-50 grid below and its stock inverse. [Raw trials](https://github.com/praysimanjuntak/onesheet/blob/v0.13.1/results/spiral-threads.json): use `v0.13.0_vs_parallel_same_threads` for the version comparison, not the separate stock Villa timings. Compare times within runs, not between machines or loads.

[Protocol frozen before measurement](https://github.com/praysimanjuntak/onesheet/blob/e7da1e00cc52782de6698fd2b9e0c12e221789cb/src/winding/spiral_protocol.json) · [Raw runs and decisions](https://github.com/praysimanjuntak/onesheet/blob/v0.13.0/results/spiral.json) · [Per-line scores](https://github.com/praysimanjuntak/onesheet/blob/v0.13.0/results/spiral-lines.csv) · [Public fits and references](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/README.md)

Apple M2, PyTorch 2.15.0, one CPU thread each, FP32. **4.43×** scan to spiral and **4.41×** spiral to surface. Median of six paired speed ratios, not six independent scrolls. Times are **stock Villa / OneSheet** in milliseconds. Each trial maps 3,072 points, including the non-flow parts of the transform. Five alternating-order repeats after both warmups, with the first 3,072 hand-line samples or a 16×192 winding-50 grid. No import, compilation, download, CT sampling, writing or training in the timing.

Runtime note: the protocol and ZIP pin Villa `0bddf2757`. The measurements ran in checkout [ee9198c85](https://github.com/ScrollPrize/villa/tree/ee9198c85fc05b42505f98edf6a9703457fcb5d7/spiral-fitting). The runtime modules used here match except for [grid generation](https://github.com/ScrollPrize/villa/compare/0bddf2757...ee9198c85#diff): the latter forces float64 angles even on lower-precision devices. Both use float64 on this CPU.

| Fit | Scan to spiral (ms) | Spiral to surface (ms) | Published f025 | Local stock | OneSheet |
|---|---:|---:|---:|---:|---:|
| MSEM6 s1 | 87.5 / 19.7 | 89.9 / 19.8 | 56.9706% | 56.9719% | 56.9719% |
| WC21 s1 | 87.6 / 19.7 | 87.8 / 19.5 | 57.3237% | 57.3231% | 57.3237% |
| FR20 s1 | 82.1 / 18.7 | 82.9 / 18.7 | 59.9874% | 59.9880% | 59.9880% |
| MSEM6 s2 | 82.3 / 18.6 | 82.4 / 18.9 | 57.1226% | 57.1226% | 57.1226% |
| WC21 s2 | 88.0 / 19.7 | 90.9 / 21.9 | 57.3830% | 57.3830% | 57.3830% |
| FR20 s2 | 90.5 / 20.5 | 90.2 / 20.5 | 60.0356% | 60.0356% | 60.0356% |

**Independent check.** The [team's 51 hand-traced lines](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/slice_lines/) have 152,139 sampled positions per fit. f025 is the fraction within a quarter winding of the line median after angular unwrapping, excluding points over three windings off. Scored counts and jump counts matched the published values on all 306 fit/line pairs. Local stock f025 differed from the published aggregate by at most 0.0014 percentage points. Compared to local stock, OneSheet changed the quarter-winding count by +1 on WC21 s1 only; all half-winding counts matched, and **zero** adjacent jump decisions changed. Across 912,834 forward evaluations the largest point displacement was 0.00835 L2 voxel; over 18,432 inverse samples it was 0.00069. Not bit-identical.

The first reconstruction used a null config override as if it meant clockwise. Both implementations agreed but FR20 s1 only scored 9.58%. Those runs were discarded. All six checkpoints resolve to **ACW** outside the hashed tensor state. The corrected replay also requires agreement with the team's published score and coverage before writing results. This is a slice-line check, not the full held-fibre / held-patch promotion test.

**Download size.** Of the 10.77 GB in the six checkpoint files, 0.99 GB was read (90.8% less). One FR20 fit uses 317,672,472 of 2,265,607,425 bytes. MSEM6 and WC21 each read 88,712,024 bytes per seed. Counts exclude dependencies, the axis and scoring files. No compression or new quantization of weights.

**Averaging didn't beat FR20.** The separate test averaged stock continuous winding before centring the lines. MSEM6 + FR20 scored 59.31% and 59.50% vs 59.99% and 60.04% for FR20 alone. WC21 + FR20 scored 59.06% and 59.03%. The two FR20 seeds together scored 60.19%. The planned gain of at least one percentage point on both seeds failed. A line-centred score cannot verify absolute winding alignment. No blended geometry is exported.

**v0.13.0 ZIP, default thread setting.** Separate FR20 s1 check with PyTorch’s default 4 threads on this host. The ZIP ran its native RK4 kernel serially. On 3,072 spiral grid samples, inverse time was 56.4 vs 20.0 ms (stock vs OneSheet, 2.82×). On the resulting scan points the forward time was 59.7 vs 19.5 ms (3.06×). [Timing and sample counts](https://github.com/praysimanjuntak/onesheet/blob/v0.13.0/results/spiral-surfaces.json).

**Surface check.** The same three public CT blocks used for the earlier fork figures, now centred on the middle of each block. For each, the local stock fit picks the nearest spiral grid position. Both transforms map the same 25×25 vertices. Each surface is sampled by bilinear interpolation of its own vertex coordinates and nearest-voxel lookup of native 9.596 µm CT, with shared contrast per pair. The XY overlay shows where each mesh crosses the slice. The middle example visibly runs through a dark gap in both versions. **4 of 691,200** raw CT values changed across the three paired views (1, 3, 0). Post hoc check on FR20 seed 1, not a measurement of whether the fit picked the right sheet.

![Three real CT surface crops and matched XY sections, stock Villa vs OneSheet](results/spiral.png)

Reproduce in the extracted ZIP: `uv run --frozen --extra train --with pyro-ppl --with einops spiral_bench.py` (all six fits, plus published scores and 51 reference lines). Raw arrays stay local. Expect minor floating-point differences across hosts. Run the focused tests with `uv run --frozen --extra train --with pyro-ppl --with einops --with pytest python -m pytest -q test_fast_spiral.py test_spiral_bench.py test_spiral_direction.py`. To regenerate the illustration from the full source checkout, use the pinned Villa path as above and run `uv run --frozen --extra train --with pyro-ppl --with einops run.py spiral_panel.py` after the benchmark. Credit: Vesuvius Challenge, Villa contributors, David Josey and the hand tracers. Code MIT; no weights, scan blocks or scoring lines redistributed.

## Find sheet switches

**PHercParis4 only.** Volume 20260411134726, level 2 (9.6 µm), 20-voxel grid pitch. Download the [kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.15.1/onesheet-switches.zip). With Python 3.13 and uv:

~~~bash
uv run --frozen switches.py auto_grown_20260420215809610_region_000 review
~~~

Pass a public patch ID or your own tifxyz folder, or several at once, then a new output folder. It reads only the parts of the public Lasagna normals and sheet density that your mesh touches. Two small patches took 50 seconds on a busy laptop. No CT, model or GPU.

- `<mesh>.points.json` opens in VC3D as points, strongest first. Each point is its own collection, so a fitter cannot mistake them for one winding.
- `alarms-strict.json` is the default list. `alarms-review.json` adds weaker markers. Both load in the [SwitchBench scorer](https://github.com/colinrobinson-labs/scroll-audits).
- `tilt` is how far the normals lean from your mesh, in voxels per edge. Above 1.5 the mesh gets **no verdict** and is left out of the lists. That usually means the wrong scroll or bad normals.
- `checked` in the printed table is the share of vertices that have both normals and density. Nothing is reported where they are missing, across holes, or within three vertices of the mesh border.

**A marker is a place to look.** Nothing is moved or cut.

### How well it finds switches

![Switches found and false alarms for six detectors, and markers raised on reviewed surface](results/step.png)

A jump counts if the mesh **stays** at its new height for three vertices instead of coming back. Height is measured along the Lasagna normals. The same jump counts for more where sheets are packed closer, because most gradual switches are only about seven voxels high.

I tuned this on SwitchBench's 75 v0 meshes, [published the cutoffs and the test](https://github.com/praysimanjuntak/onesheet/blob/57721b6be27728b53195dde74082c1cd69c91528/src/winding/step_protocol.json), then [scored the 162 added meshes once](results/step.json):

| On the 162 added meshes | v0.11, same false alarms | v0.15 | Gain, 95% patch interval |
|---|---:|---:|---:|
| Strict: switches found, of 156 | 51 | **77** | +16.7 points (+9.6 to +24.2) |
| Review: switches found, of 156 | 56 | **88** | +20.5 points (+12.6 to +28.7) |
| Strict: gradual only, of 93 | 12 | **32** | |
| Mean recall at 0.2–0.8 false alarms per 100 mm | 0.309 | **0.437** | +0.128 (+0.031 to +0.253) |

- **Expect about 0.5 false alarms per 100 mm on new meshes**, not the 0.30 seen while tuning. Strict gave 42 false alarms over 8.52 m of clean runs.
- **It also wins at equal numbers of markers**, counted or not: 62 vs 50 switches at 1,251 markers, 76 vs 61 at 1,603, 88 vs 76 at 2,032.
- **Reviewed bands:** if v0.11 is tightened until it raises only 271 markers there too, it finds 38 of the 156 switches. I added this [check](results/step-bands.json) after the frozen test.
- **Sheet density is what helps.** Without it, mean recall falls to 0.287. One density for the whole mesh reaches 0.414. This test cannot separate that from 0.437, so I don't claim the *local* density matters.
- **It does not carry over to PHerc0332.** I ran it unchanged on the [597 patches held back](https://github.com/praysimanjuntak/onesheet/blob/4ebbbb651799713ca30780040ae2b3ebe8aaaa55/src/winding/held_protocol.json) from the team's fits there. It raised [2,608 markers](results/held.json) on 154 cm², and the FR20 fit changes winding at only 7% of them. That scan's normals lean much further from the meshes, and a steady lean adds up like a jump. The tool now refuses such meshes.
- **Review is worse in tight areas.** Where sheets are under 12 voxels apart it raises twice as many false alarms as v0.11 (0.64 vs 0.32 per 100 mm). Strict does not (0.21 vs 0.27).
- The scorer ignores markers that sit only near a switch its author rejected: 300 of 1,643 strict markers, against 209 of 1,251 for v0.11 as released.
- All 237 meshes together: 113 of 213 at 0.40 per 100 mm. That includes the 75 used for tuning. The added meshes are public and earlier detectors were scored on them, so this is a frozen test, not a blind one.

The answer key and scorer are [Colin Mark Robinson's](https://github.com/colinrobinson-labs/scroll-audits).

## Export fitting patches

**PHercParis4 only.** Volume 20260411134726, level 2 (9.6 µm), 20-voxel grid pitch. Download the [kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.12.0/onesheet-pieces.zip) and [offline index](https://github.com/praysimanjuntak/onesheet/releases/download/v0.12.0/onesheet-pieces.html). Open the HTML in a browser to find a patch; the map shows the proposed cuts, not whether they are correct. From the extracted ZIP with Python 3.13 and uv:

~~~bash
uv run --frozen split_mesh.py apply auto_grown_20260420215809610_region_000 review
~~~

The example downloads one small public mesh from Hugging Face and verifies its source hashes. It writes two independent tifxyz folders under `review/`, with 2,411 and 962 valid quads. No model, CT or Lasagna download for packaged masks. No coordinates move. `onesheet_origin_rc` in each `meta.json` gives the crop's source grid origin. IDs are stable for identical geometry. Choose a **new** destination each time.

- **Start with partial reference support:** `uv run --frozen split_mesh.py shortlist shortlist` fetches 26 sources and writes 34 pieces grouped by source. Each has at least 100 retained quad centres matched to one reviewed band and no detected contradiction. This is a **post-score** selection, not independent validation. It is not necessarily new coverage. Do not evaluate on those bands after using these flags to choose training inputs.
- **Inspect a source:** `apply` with any ID from the index emits all its unflagged candidates, including unreviewed ones. It skips flagged pieces. The full masks, including the failures, are in `data/winding/pieces.npz`; keys are source IDs (positive vertex labels, zero omitted). `<ID>_removed` marks discarded quads. `pieces.json` records the 1,033 source file sets, SHA-256 hashes and counts before screening. `piece-review.json` stores one status per label, starting at ID 1. A trace can yield no exportable pieces.
- **Other unannotated Paris 4 grids in this exact frame:** `uv run --frozen split_mesh.py paris4 my-grid.tifxyz out`. This reads public Lasagna byte ranges, potentially several GB on a large grid. It cannot infer the volume from XYZ; don't use it for another scan. It does not apply the post-score reference screen. Leave annotated folders intact: the command refuses winding or overlap files. Auxiliary channels are not transferred.

**Inspect each candidate against CT in VC3D. Replace the original; never fit both.** For an isolated trial with Villa's `vc_object_ingest` installed, from the directory containing `review/`:

~~~bash
vc_object_ingest --db trial.vcobj --author "$USER" --volume-uuid s1-reference --scale-factor 1 --surface review
~~~

Use a new store and the volume UUID matching your level-2 fit manifest. The one-cell erosion is already applied (`spiral_patch_erode_cells: 0`). In a restricted z range Villa may keep only the largest remaining connected region per piece. These candidates must **not** be treated as human verified. Villa's default square-root weighting would increase total draw weight by 22.6% on the 796 inputs before screening. For a comparison, use `patch_sampling_area_exponent: 1` in both arms, or adjust the `onesheet-` prefix in `patch_sampling_name_weights`. A common prefix does not make pieces independent. [Results, limitations and replay](https://github.com/praysimanjuntak/onesheet/tree/v0.12.0#whole-patch-comparison).

## Whole-patch comparison

![Matched XY sections on public CT: one real separation, one missed conflict and one split of a supported interval](results/pieces-ct.png)

**Read the markers:** A and B are the endpoints used in scoring. In XY they are projections, with signed offsets from the displayed slice. Check the two IDs: equal positive IDs can still be connected around a visible gap; an ID of zero means that endpoint was dropped. All panels show the method before the final conflict screen.

![Ordinary auto-grown regions: CT sections through both measured endpoints, including the only supported interval split in these regions](results/pieces-ordinary.png)

**Why two sets?** The original XY criteria yielded only large legacy grids. For this additional illustration I excluded those grids, removed the XY depth and border restrictions, and drew one ordinary source then one interval per outcome (seed 2212). The new cross sections pass through A and B and are perpendicular to the local surface. They are not XY slices. The ordinary pools include 195 splits missed by the direct cutoff, 183 misses and just one over-cut, so these three rows do not estimate prevalence. [Exact endpoints, axes and sampling counts](results/pieces-ordinary.json).

The fitter can sample **anywhere on a connected patch**. An edge cut in a row may leave a path around it. I used Villa's default eroded vertex mask and largest eight-connected quad component, full z range. I grew a wall through weaker links (6 voxels of signed travel) connected to strong ones (16), split at that wall and grew each surviving core back up to three steps without joining it to another core. Components under 16 quads are dropped. Mesh vertices never move. [Algorithm](src/winding/pieces.py) · [Fixed inputs and outcomes](src/winding/pieces_protocol.json).

**What was tuned:** the first rule, 8/14, failed its area target (84.1% on SwitchBench's added patches). I used both SwitchBench subsets to select the 6/16 restoration rule. Those 237 sources are development data. I then scored 796 *other* meshes, excluding all event, negative and multi-wrap origins by filename. The comparison cutoff uses the nearest pooled area among integer 8–20, not reference labels. New source IDs do not guarantee spatial separation. All measurements below are **before** the flag filter.

| 796 other meshes | Eligible quads kept | Conflicts blocked / 11,840 | Both ends retained apart | Supported local links kept | Supported whole-patch mass kept |
|---|---:|---:|---:|---:|---:|
| Original | 100% | 0 | 0 | 100% | 100% |
| Cut every 32 rows and columns | 94.57% | 2,902 | 2,900 | 75.67% | 4.50% |
| Direct cutoff 12 | 92.96% | 1,984 | 42 | 98.58% | 95.31% |
| OneSheet 6/16 | 93.30% | 3,290 | 997 | 97.88% | 92.89% |

**Interpretation.** A conflict is blocked if the endpoints no longer share a fitting piece. Of the 3,290 blocked, 2,293 lost at least one endpoint. **8,550 remained joined.** Compared with direct 12, the difference was +11.03 percentage points [6.13, 16.83] for blocking conflicts, −0.70 [−1.75, 0.10] for keeping supported short links (95% source-lineage bootstrap, seed 2212). Seven source lineages improved, seven worsened, four tied on blocked counts. Against tiling, blocking was inconclusive (+3.28 points [−5.39, 14.47]); the advantage was preserving support. The selected mask would block 597 in expectation under a within-mesh, chart and direction label shuffle; 1,875 if each bad interval was relocated anywhere eligible in the same direction on that mesh.

**What the reference can tell us.** Three reviewed charts gave judgements on 753,552 of 6,736,433 candidate intervals (43 of 796 meshes; conflicts on 18 lineages). These are overlapping observations, not independent labels. I projected both ends and their outer neighbours for each eight-edge interval. Locally contiguous ends within 16 chart cells support a link; at least 40 cells contradict it; other cases are unscored. Seven legacy meshes supply 11,410 of 11,840 contradictions. Without those, OneSheet blocks 247/430 vs 62/430, but the interval on the difference spans zero (−10.37 to +67.24 points). Beyond 100 voxels from all 237 SwitchBench meshes: 190/274 vs 69/274 on eight conflict lineages. No mesh met the near-identical-vertex exclusion; that test cannot rule out shared ancestry or regridding. [Results, subsets and controls](results/pieces-external.json) · [Area and fragmentation](results/pieces-area.json).

**Beyond short links.** The [whole-patch test](results/pieces-turns.json) compares continuously unwrapped angles on each source and reference, including legitimate multiple turns. Of 571,161 matched quad-centre observations on 44 sources, estimate conflicting pair mass by exact group counts, weighted by chart-covered input quads. OneSheet removed 46.46% of that mass vs direct 12's 26.07%; only 18.55% vs 0.37% was separated while retaining both ends. For *all* original quads, the chance two draws from a patch still share a piece falls to 82.08% vs 86.59%. No fit was retrained.

**Existing Vesuvius inputs:** [Fiber and winding-ray results](results/pieces-inputs.json). On the team's explicitly framed evaluation fibers, 16/18 matched intervals survived vs 17/18 for direct 12. With all 645 files using the documented level-0 convention, 1,063/1,245 survived vs 1,083. This counts patch–interval matches, not distinct fibers. Separately, I sampled up to 32 per class, patch and chart for a local comparison to published winding-model crossings. Of 1,873 with ray support, OneSheet kept 1,397/1,405 supported and still joined 340/468 conflicting links. At a matched supported count a maximum-ray-step proxy joined 419 conflicts. Its fixed half-turn rule joined 336 and kept 1,306. This is a local proxy, **not** a comparison to a full trained spiral. [Criteria and sampling](src/winding/input_checks.json).

**Screening after scoring.** I flagged 60 of the 1,628 external pieces for joining a conflicting interval or exhibiting mixed winding offsets. They contain **2,183,972 of 3,399,911 retained quads**; a flagged piece is not wrong everywhere. Withholding them leaves 1,215,939 quads: only 33.4% of raw eligible area, mostly unreviewed. The shortlist is smaller again: 34 pieces / 59,608 quads, not 93% verified coverage. I also withheld development pieces still joining confirmed transitions or four-step flanks. [Outcomes](results/pieces-review.json) · [XY section coordinates and sample checksums](results/pieces-ct.json). Surface and XY images use open-data CT sampled on the source grid, one seeded site per outcome, not a claim that every point shown is correct. Data: Vesuvius Challenge, EduceLab-Scrolls; [attribution and licenses](LICENSE).

### Reproduce the patch study

From this checkout, first use the [v0.11 setup](#winding-evidence-and-limits) for the pinned SwitchBench kit, source grids and `cuts.npz`. Extract the [v0.12 kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.12.0/onesheet-pieces.zip) into a separate directory and copy its `data/winding/` files into `data/winding/` here. Save [the additional edge scores](https://github.com/praysimanjuntak/onesheet/releases/download/v0.12.0/onesheet-external.npz) as `data/winding/external.npz`. To regenerate the latter from the pinned normals instead, use `uv run --frozen run.py piece_data.py scores` (several GB of byte ranges). If you don't have the external meshes, run `piece_external.py area` once with the downloaded masks to fetch them before rebuilding. Full replay uses the Challenge data server under [its terms](https://dl.ash2txt.org/LICENSE.txt); the short export does not need those reference inputs.

~~~bash
export PYTHONPATH="$PWD/data/winding/switch"
uv run --frozen run.py piece_natural.py v0
uv run --frozen run.py piece_natural.py new
uv run --frozen run.py piece_restore.py
uv run --frozen run.py piece_data.py build
uv run --frozen run.py piece_external.py area
uv run --frozen run.py piece_external.py evaluate
uv run --frozen run.py piece_turns.py
uv run --frozen run.py piece_review.py
uv run --frozen run.py piece_inputs.py
uv run --frozen run.py piece_panel.py
uv run --frozen run.py piece_bundle.py
~~~

## Apply edge cuts

From the extracted [Cuts ZIP](https://github.com/praysimanjuntak/onesheet/releases/download/v0.11.0/onesheet-cuts.zip), use Python 3.13 and uv. The [alarm JSON](https://github.com/praysimanjuntak/onesheet/releases/download/v0.11.0/onesheet_alarms.json) is also ready for the [SwitchBench scorer](https://github.com/colinrobinson-labs/scroll-audits). To try one real mesh:

~~~bash
uv run --frozen cuts.py apply auto_grown_20260420125051893_region_003 review
~~~

This fetches only that patch from the Vesuvius Challenge public Hugging Face bucket and checks the file hashes. It writes a new folder: `slips.npz` has valid vertices, row and column edge scores and review markers in XYZ. `onesheet_strips.json` contains separate row and column paths. This example gives 60 strips and one edge cut. Inspect before use; missing normal support also breaks a path. This does not fill a gap, move a point, or rewrite a surface. Each row and column is a proposal, not independent supervision. Large meshes can produce very large JSON files.

- The 237 patch IDs and hashes are in `data/winding/cuts.json`. `uv run --frozen cuts.py replay` fetches all the patch grids (~30 MB) and recreates `data/winding/onesheet_alarms.json` from the saved scores. Score arrays require no CT, model or Lasagna download. The grids themselves are not in the ZIP.
- For your own mesh: `uv run --frozen split_paths.py patch.npz review`. Supply `xyz` and `normal_xyz` as matching H×W×3 arrays. Coordinates: positive XYZ in ~9.6 micron voxels, grid pitch ~20 voxels, invalids NaN. Use a **separate material normal field**, e.g. from Lasagna, not normals derived from the very surface being checked. Normal signs may flip. Scores integrate displacement across the normal over 1, 2, 4 or 6 edges, requiring a parallel witness within two grid lines. The review cutoff is 19 voxels, not a probability or a universal value.
- For checking the exact version against other tools, use the published 19-voxel marker set in tuned mode. It was calibrated with v0 negative runs. The run at 10 is a failed primary test, not the default. The released mesh outputs are for review, not proof of better unrolling.

**Review, not automatic repair.** On the full test the cuts interrupted 267/1,159 labelled transitions (126/746 in the added subset). They interrupted every labelled transition in only 8/213 switch events. On gradual switches OneSheet trailed sheetfit 17/122 to 22/122. There were 0.35 false alarms/100 mm on benchmark runs but a projected 1.42/100 mm on three large reviewed bands, counting every alarm there as false in a 2 mm corridor.

## Replay supported ink paths

From the extracted [Strokes ZIP](https://github.com/praysimanjuntak/onesheet/releases/download/v0.11.0/onesheet-strokes.zip):

~~~bash
uv run --frozen replay_strokes.py --output reviewed.json
~~~

The included 19³ CT cutouts cover 7,649 endpoints on 237 continuous ink paths from eight public PHercParis4 segments. On CPU, this rebuilds the geometric decisions, checks the unfiltered trial against its hash, then applies the supplied review mask. It writes only the **150 strips / 1,309 points** whose surviving edges all have local support from a reviewed band. [Just the VC3D document](https://github.com/praysimanjuntak/onesheet/releases/download/v0.11.0/onesheet_supported.json). The coordinates are XYZ at level 2 (9.6 microns), scan `20260411134726`. There are no absolute or relative winding numbers. Source ink is already public. These paths are not transcriptions, new ink annotations or evidence that the fitter improves.

The review mask was made **after** scoring. The initial CT filter emitted 591 strips with 6,435 edges; of these, only 1,243 had support, 5,191 were unresolved and **one was contradicted**. The distributed selection excludes all unresolved and contradicted edges and drops runs shorter than four points. Don't evaluate a fit using these proposals against the same reference bands. The bands may share upstream traces with the segments. Even the supported paths need review.

The 150 supported strips span 228.6 mm on six segments, not necessarily unique coverage. Villa's [point reader](https://github.com/ScrollPrize/villa/blob/5a4388f08cc547e6a1a037f949173e731a3e7aa2/spiral-fitting/point_collection.py) and training-strip sampler retained all 1,309 points at 16-voxel spacing. This tested ingestion, not fitting.

To choose between two possible continuations of a line: `uv run --frozen choose.py forks.npz choices`. Supply `xyz` shaped (N,3,3) ordered anchor, candidate 1, candidate 2, in XYZ at ~9.6 microns and `ct` shaped (N,3,19,19,19), raw uint8 in ZYX centred on the nearest voxel of each point. `choice` in `choices/choices.npz` is 1 or 2 only if exactly one passes, otherwise 0; `passed` gives both tests. With optional `prior` decisions (N,) in {0,1,2}, the rule replaces an existing decision only when unambiguous and leaves prior abstentions untouched. The selected pairs are written to `onesheet_links.json`. Use for **same-fiber continuations**, not for crossings of two different fiber families.

**Do not override a good full fit.** I also evaluated the two published [FR20 transforms](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/fr20/), without retraining. Using CT first *increased* errors from [38 to 40](results/forks-fr20-s1.json) and [35 to 39](results/forks-fr20-s2.json) on 879 forks. On the same 596 forks CT chose, the fits made 19 and 17 errors vs CT's 21. Selecting their own 596 highest-margin decisions, each made just 8 errors. These are fork decisions, not a change to the overall fit score.

## Winding evidence and limits

![Natural switch comparisons, including false alarms and exact cuts](results/slip.png)

**Natural switches.** All 237 PHercParis4 input meshes matched [Colin Mark Robinson's SwitchBench-natural v1](https://github.com/colinrobinson-labs/scroll-audits/tree/4f515ff54de76a2aab5c4f7b3eebe9fb144966f0). I re-scored the published [sheetfit frozen alarms](https://github.com/mstege/sheetfit/tree/71e7d31fa714a8119192948318ae5bdae11d989d/results/switchbench) and tifxyz-doctor any-cue alarms with the same kit. No confirmed event or reference surface enters the detector. Lasagna training overlap is unknown. The answer key is not all human-verified; one reviewer agreed with 10 of 12 callable positive examples.

- The [primary test](results/slip.json) caught 184/213 events, but 7.81 false alarms per 100 mm failed the target. After seeing aggregate scores I [calibrated](results/slip-followup.json) on **v0 false alarms only**, choosing the smallest tested cutoff from 16 upwards matching or beating doctor's count. The added subset wasn't used to choose 19 but isn't a blind test.
- [At 19](results/sheetfit.json), all 213 events: 76 vs sheetfit's 54, false alarms/100 mm 0.353 vs 0.420. Abrupt: 59/89 vs 31/89. Gradual: **17/122 vs 22/122**. On the added patches the paired recall difference was +10.90 points (95% patch bootstrap +2.60 to +19.23); the false-alarm difference was −0.117 per 100 mm (−0.437 to +0.169). Ordering the alarms by XYZ or shuffling ten times did not change OneSheet's 58 pooled false alarms. [Three reviewed bands](results/slip-bands.json) gave 416 alarms over 587.45 cm². Counting every one against the detector projects to **1.42 per 100 mm** in a 2 mm corridor, worse than on the benchmark's clean runs. Different population and denominator.
- **Independently rescored.** From the released alarms, [Colin Mark Robinson reproduced](https://discord.com/channels/1079907749569237093/1554859912062836807/1584926796506206293) 76/213 at 0.353 and 50/156 on the added patches. His [leaderboard](https://colinrobinson-labs.github.io/scroll-audits/leaderboard/) lists it as tuned.
- **Running [sheet-guard v0.2.0](https://github.com/archie-fox/sheet-guard/releases/tag/v0.2.0) as well was no better than loosening OneSheet.** Both find 51 of the same switches. OneSheet alone adds 25 and Archie Fox's CT + geometry detector adds 14, 10 of them gradual. Together they reach 90/213 with 112 false alarms. OneSheet loosened to a cutoff of 17.4 also reaches 90/213, with 106. Both miss 123, of which 95 are gradual. [Comparison fixed in advance](https://github.com/praysimanjuntak/onesheet/blob/fc1f328ee430599c2ef6c56180241035e1b1b2ff/src/winding/union_protocol.json) · [all counts](results/union.json).
- A 1 mm hit does not guarantee a safe cut. At 19, 267/1,159 indicated transitions were actually cut. At least one transition was cut in 56/213 events, all transitions in just 8. Two of 1,261 clean runs split. The other runs preserved 16.38 m of 16.41 m. We haven't established an improvement in a whole spiral fit.
- [Placement control](results/cut-control.json), post hoc: 11,642 cuts among 3,533,936 available edges. Scattering exactly as many cuts at random within each patch, grid direction and 16×16 tile gives an expected 38.85 interrupted switch transitions and 7.51 split clean runs, vs 267 and 2 observed. On the added subset it is 17.63 vs 126 interrupted transitions. These are overlapping intervals, not independent examples.

**Endpoint choice.** The [fixed CT rule](src/winding/bridge_protocol.json) estimates a normal at each end of a short gap from the local 3D image gradients, aligns their signs and tests motion across the sheet. On [Paris4](results/bridge.json) it retained 4,755/5,257 eligible same-winding links and accepted 0/1,495 eligible one-winding steps, including 0/471 under 15 voxels. These are mostly along-sheet vs across-sheet examples, not independent tests of arbitrary links. No 99% precision claim.

![Selected real PHerc0332 continuations, including a wrong choice](results/forks.png)

[PHerc0332](results/forks.json): two almost equally distant choices at each of 879 anchors from 51 hand-traced lines. One continuation follows the line and the other sits on its next turn. CT made 21 errors among 596 decisions and abstained 283 times. In a [post-hoc equal-coverage comparison](results/fork-budget.json), using CT when unambiguous and otherwise keeping the original call changed 107 errors to 60 on 853 decisions for the windcon ray proxy and 118 to 66 on 869 for the WSM hybrid proxy. This also introduced 8 and 11 new errors respectively. These are local interpolations of published ray stores, **not** new neural inferences, winding-count fits or sheet-reading scores.

**Do not override a good full fit.** I also evaluated the two published [FR20 transforms](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/fr20/), without retraining. Using CT first *increased* errors from [38 to 40](results/forks-fr20-s1.json) and [35 to 39](results/forks-fr20-s2.json) on 879 forks.

[Same-fiber transfer](results/transfer-forks.json) gave 4 errors in 48 decisions (81 opportunities) on PHerc1451, 3 in 168 (212 opportunities) on PHerc0139. Only 10 and 32 fibers contributed. [Between different fibers](results/branches.json) the gate rejected 49 of 50 eligible ordinary branch links. It is unsuitable there. On [native 0846B](results/seam.json) a separate reciprocal matching test accepted 189,815/329,914 nearby pairs. The z11 cut has a median 11.92-voxel jump along the normal at 58 measurable crossings. The nearest WSM cell centres show only 0.09 voxels median normal travel at 102 crossings. Neither surface establishes which side is correct. Untraced locations are unknown, not blank.

**Why not recover more training ink?** [All 27 PhaseSnap grids](results/frontier.csv) had ~34.99 cm² of dropped supervision. Even if every eligible location were recoverable, accepting three of four corners and no switched ones could add at most 4.73 cm² by the supervision-sampled bound. Allowing two or three raises that to 8.90 cm², still below 12. No new 3D ink training labels were made from those holes.


<details><summary>Recreate the studies from a checkout</summary>

Use `uv run --frozen run.py NAME.py` in the repository. The archive commands above run directly inside extracted kits; don't run the expensive source builds just to try an export. The protocols and input checksums live in [src/winding](src/winding/). Sources: [team spiral datasets](https://dl.ash2txt.org/datasets/spiral_datasets/), [terms](https://dl.ash2txt.org/LICENSE.txt), [open-data CT](https://scrollprize.org/data), [PhaseSnap](https://huggingface.co/datasets/domenicor046/phasesnap). Some regeneration commands stream several GB. Do not commit the downloaded inputs.

1. `frontier.py` and `seam.py` run the [coverage](results/frontier.json) and [seam](results/seam-review.csv) studies independently. The first uses the same 4× centre sampling as PhaseSnap's coverage report, with an upper allowance for hygiene and rounding, not exact accepted placement voxels. On the second, the seam was located after looking at the geometry. Untraced Koenders/WSM points aren't negative examples. WSM and z11 are not independent expert readings.
2. Run `bridge_score.py` (Paris4), then `forks.py`, `fork_budget.py` and `fork_panel.py` (0332). A ray proxy projects both endpoints on up to five nearby published rays and interpolates their level differences; no extrapolation. Sources: [windcon](https://github.com/praysimanjuntak/windcon/releases/tag/annotation-free-0332) and [TAUIL-Abd-Elilah's WSM hybrid](https://github.com/TAUIL-Abd-Elilah/wsm-winding-constraints-0332/releases/tag/store-v1), not WSM v3 or S4. `branch_score.py` and `transfer_forks.py` use the [public fiber files](https://huggingface.co/buckets/scrollprize/datasets/tree/spiral) and open-data axes.
3. Run `strokes.py`, `strokes_score.py`, then `replay_strokes.py`. The geometric filter must be run before review. To import the final `data/winding/onesheet_supported.json` into a **separate test copy** of a Villa object store, use `vc_object_ingest --db TEST.vcobj --author YOUR_NAME --derive-uuids DATASET_NAMESPACE_UUID --volume-uuid FIT_VOLUME_ID --scale-factor 1 --point-collections data/winding/onesheet_supported.json`. This assumes the reference frame itself is level 2. Use the dataset's actual UUID namespace and volume ID. [Villa import guide](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting#one-time-dataset-ingest).
4. To regenerate the natural-switch scores, use Robinson's kit at the exact revision below. In a fresh repository root:

~~~bash
git clone https://github.com/colinrobinson-labs/scroll-audits data/winding/switch
git -C data/winding/switch checkout 4f515ff54de76a2aab5c4f7b3eebe9fb144966f0
export PYTHONPATH="$PWD/data/winding/switch"
uv run --frozen --with huggingface_hub python -m tools.switchbench_kit fetch --corpus data/winding/switch/results/switchbench_natural_v1_events.json --out data/winding/switch/patches
uv run --frozen run.py slip_score.py
uv run --frozen run.py slip_followup.py
uv run --frozen run.py sheetfit_control.py
uv run --frozen run.py slip_bands.py
uv run --frozen run.py slip_panel.py
uv run --frozen run.py cuts.py build
uv run --frozen run.py cut_control.py
uv run --frozen run.py cuts.py replay
uv run --frozen run.py winding_bundle.py
~~~

5. The optional FR20 fork comparison uses [Villa 0bddf2757](https://github.com/ScrollPrize/villa/tree/0bddf2757ea1e97572e86d06d448d8e4a7e207b3/spiral-fitting) on CPU. Run `forks.py` first, then `PYTHONPATH=/path/to/villa/spiral-fitting uv run --frozen --extra train --with pyro-ppl --with einops --with tqdm run.py fit_forks.py s1` and repeat with `s2`. The checkpoints are ~2.27 GB each and include a large input manifest. Use a machine with adequate RAM and disk; no model weights ship here.
The benchmark matches within 1 mm, caps events at 3 per patch, and de-duplicates false alarms within 0.5 mm. The additional intervals resample paired patches (fork intervals: whole lines), not individual voxels. A derived review marker can be near an event without cutting any labelled transition. These are empirical results, not a claim of a prize or official endorsement.

</details>

## Try six training crops

Save [onesheet-rescue.html](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-rescue.html) and open it in a browser. Move through the 17 CT planes or point at any panel to compare the same native pixel. The **296 test crops** tab shows every V4 label comparison, sorted by how many calls were excluded, not by success. Choose **More errors** to inspect the 26 crops where the filter lost. It improved 125, tied on 70 and dropped nothing on 75. The colored pixels are mistakes **still retained**. The three 0841 views may overlap.

The separate [NumPy sample](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-rescue-sample.npz) contains only the six PHerc0814 training examples shown in the viewer. It includes the control and filtered masks, not evaluation labels. These median examples are for loader integration, not representative performance estimates.

```python
import numpy as np

with np.load("onesheet-rescue-sample.npz", allow_pickle=False) as d:
    ct = d["ct"]  # uint8 [6, 17, 128, 128]
    control, filtered = d["uncertain"], d["opposing_fine"]
    for code in (1, 2):  # blank, ink; zero is ignored
        np.testing.assert_array_equal(
            (control == code).sum((1, 2)), (filtered == code).sum((1, 2))
        )
    print(d["sid"][0], d["origin_yx"][0], d["score_names"])
```

`target` is the stricter two-scan alternative. `index` selects the original crop in `train/<sid>.npz`. To rebuild the preview from the complete kit, run `uv run --frozen run.py rescue_gallery.py` in the source checkout with the kit's `data/rescue/` and `results/` available. Outputs are in `data/dist/`.

## Run Fusion on CT

[Download the reader](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-reader.zip) and unzip. Two ways to try the same two-scan fit in `onesheet-reader` (Python 3.12+):

**1. Existing predictions, no model download.** The sample includes five native 384px-reader outputs on the smallest full evaluation window, PHerc0306B ec. Run on CPU with NumPy:

~~~bash
shasum -a 256 -c SHA256SUMS
uv run --no-project --with numpy python fusion.py apply native combined.npy --arm dual
~~~

Replace `native` with a directory of aligned 2D probability maps named `argus_v3.npy`, `reader_v3.npy`, `reader_v4.npy`, `scribble_pu.npy`, `ink_9um.npy`. Supply floats in [0,1] or uint16 spanning 0–65535, higher means ink. Match depth order, orientation, origin, shape and scale before combining. Equal shapes alone don't establish registration. For the matched single-scan control, use `--arm single` and a different output name.

**2. Raw surface CT to an ink map on CPU.** This runs the 256px DynConv pipeline, not the 384px comparison. On first use it downloads five checksum-pinned exports (~190 MB) to `models/`. No PyTorch or GPU. Try the same ec window:

~~~bash
uv run --no-project --with numpy --with onnxruntime==1.32.0 --with requests --with numcodecs --with tifffile --with pillow python fusion_reader.py data/bench/ct/ec_11_994172024_19_22.npy cpu.npy --arm dual
~~~

For your own image, replace the CT path with a native, flattened, centered **uint8 [17,H,W]** NumPy array in the readers' depth order. H and W must each be ≥256. See [the input manifest](results/bench-cases.json) for the demo origin and layer sources. No automatic flipping, depth search or threshold. Both commands write a new float32 [H,W] array of ink scores in [0,1]. The sample is for evaluation only, not training.

The method fits **five weights**, not a new backbone. It improves the equal-weight five-reader baseline here, but costs five passes and doesn't consistently beat stock Argus. [All comparisons and limitations](https://github.com/praysimanjuntak/onesheet/tree/v0.10.0#fusion-transfer). Credit Vesuvius Challenge, Vincent Lemonnier and contributors, ruiconte, Domenico Russo, ScrollPrize and archie-fox. MIT code; CC BY-NC 4.0 derived data and fitted weights; see [LICENSE](LICENSE).
## Fusion transfer

**Fitting the weights helped. Using two scans instead of one was a tradeoff.** Both fits ranked ink above background better than the equal five-reader mean on all eight views, in both pipelines. The two-scan fit lowered the false-positive rate (FPR) compared with the single-scan fit on all four scroll averages, but lost slightly on overall average precision (AP). It **failed** our [replacement rule](https://github.com/praysimanjuntak/onesheet/blob/00e096f55126f44377fb1aaa16e439c85d353268/fusion_protocol.json). No universal winner; if you only have budget for one pass, start with stock Argus V3.

Same 15,679,236 evaluation sites, AP / blank FPR at ≥80% recall. Higher AP and lower FPR are better. Average views within a scroll, then weight the four scrolls equally. Only PHerc0814 was used to fit the new coefficients. It also appears in the training data of [Argus V3](https://huggingface.co/ruiconte/argus-v3/blob/dc8eaad65adda3722a8c57d93fb5cb98811e845b/README.md#how-it-was-made) and [ink_9um](https://huggingface.co/scrollprize/ink_9um/blob/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/README.md). Argus V3 reports no training or selection on 0841 or 1447. We cannot establish that every reference was unseen by all five upstream readers. Some views overlap. The two pipelines are not independent datasets.

| Reader | Primary: 256px DynConv | Follow-up: 384px native |
|---|---:|---:|
| Argus V3 | 0.76942 / 19.06% | 0.78347 / 17.16% |
| Reader V3 | 0.75469 / 22.25% | 0.77082 / 19.99% |
| Reader V4 | 0.72732 / 23.99% | 0.73986 / 22.12% |
| Scribble PU | 0.70109 / 29.39% | 0.74097 / 23.98% |
| ink_9um | 0.52518 / 51.04% | 0.51715 / 52.07% |
| Argus + Reader V3 mean | 0.77129 / 19.46% | 0.78420 / 17.98% |
| Equal five | 0.77238 / 20.23% | 0.78560 / 17.93% |
| Single-scan fit | 0.78159 / 18.44% | 0.79341 / 16.69% |
| Two-scan fit | 0.78149 / 18.22% | 0.79236 / 16.59% |

**256px** · [Every view](results/fusion.csv) · [All metrics](results/fusion.json). ONNX Runtime CPU, z-score. The two-scan fit made **253,712 fewer false-positive calls** than the five-reader mean (2,779,524 vs 3,033,236). True positives: 2,959,989 vs 2,959,988, including ties. Raw pooled calls are not independent annotations or the equal-scroll metric. Both fits still trail 384px stock Argus on AP and FPR.

| PHerc | Argus V3 | Equal five | Single-scan fit | Two-scan fit |
|---|---:|---:|---:|---:|
| 0841 | 0.75868 / 21.41% | 0.74477 / 23.47% | 0.75541 / 21.51% | 0.75598 / 21.32% |
| 1447 | 0.67980 / 35.00% | 0.67343 / 35.96% | 0.68052 / 34.48% | 0.68074 / 34.24% |
| 0306B | 0.88711 / 7.47% | 0.92604 / 5.75% | 0.93170 / 4.77% | 0.93298 / 4.49% |
| 0846B | 0.75209 / 12.35% | 0.74530 / 15.73% | 0.75871 / 12.99% | 0.75627 / 12.84% |

![Same four crops, primary CPU fits and controls](results/fusion.png)

**384px** · [Locked follow-up](https://github.com/praysimanjuntak/onesheet/blob/a0adbda5c7294a54860145835bda62c6cfb1d22d/fusion_native_protocol.json) · [Every view](results/fusion-native.csv) · [All metrics](results/fusion-native.json). After seeing 256px outcomes, we applied **unchanged coefficients** to native maps. CUDA FP16 inference, percentile clipping, median/MAD normalization, 192 stride, Hann blend, no test-time augmentation. This changes several things, not just crop size. We reused both original 384px stock maps and ran the other three checkpoints on the same tiles. This compares five passes with one, not equal compute against an augmented single reader.

| PHerc | Argus V3 | Equal five | Single-scan fit | Two-scan fit |
|---|---:|---:|---:|---:|
| 0841 | 0.76781 / 19.14% | 0.75819 / 20.77% | 0.76653 / 19.20% | 0.76651 / 19.12% |
| 1447 | 0.68853 / 34.27% | 0.68179 / 34.41% | 0.68796 / 33.43% | 0.68737 / 33.28% |
| 0306B | 0.92534 / 4.29% | 0.94004 / 4.20% | 0.94852 / 3.15% | 0.94976 / 2.99% |
| 0846B | 0.75220 / 10.94% | 0.76237 / 12.33% | 0.77065 / 10.99% | 0.76579 / 10.98% |

Relative to stock Argus the two-scan AP gains came from 0306B and 0846B, **not 0841 or 1447**. Relative to the single-scan fit it made **12,515 fewer false positives** (2,599,331 vs 2,611,846), with the same TP count in every view (2,959,988 total), but mean AP fell by 0.00106. The FP reduction was not uniform: the small ec view had 89 more. Recall is matched by construction, not by a threshold learned on training data.

![Same four native regions including local failures](results/fusion-native.png)

The pictures show the same four fixed 256px regions, not a search for favorable differences. Thresholds come from entire views. For the offline replay in `onesheet-field`:

~~~bash
uv run --no-project --with numpy python fusion_score.py
uv run --no-project --with numpy python fusion_score.py --native
~~~

The second command reads five uint16 score vectors per view in `data/native-fusion`. The same weights and model order are used for both. [Fit your own](https://github.com/praysimanjuntak/onesheet/tree/v0.10.0#fusion-training-data).

## Field full-window replay

[OneSheet Field](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-field.zip) · [Fixed plan](https://github.com/praysimanjuntak/onesheet/blob/b5472d9d625c997dccce275046127dbc143bc66c/field_protocol.json) · [Every reader and view](results/field.csv) · [Decision and guard](results/field.json). No model downloads for scoring. In the extracted `onesheet-field` directory (Python 3.12+):

~~~bash
shasum -a 256 -c SHA256SUMS
uv run --no-project --with numpy python field_score.py
~~~

**Did the CPU export fix hold beyond the original crop?** Yes, for this comparison. On Intel i7-14700, the public DynConv exports were closer to their own FP32 reference in AP on **39 of 40** full reader/view pairs. Mean absolute AP difference fell **0.005585 → 0.001055**, or 81.1%. The absolute blank FPR difference at ≥80% recall fell **0.926 → 0.183 percentage points**, or 80.2%. These are reductions in drift, not reductions in the overall error rate. All five readers improved on mean absolute AP difference. The exception at view level was Reader V4 on 1447 w060: static AP was 0.00171 above FP32 and DynConv 0.00227 above, better AP but farther from the reference.

| PHerc | Static AP gap | DynConv AP gap | Static FPR gap | DynConv FPR gap |
|---|---:|---:|---:|---:|
| 1447 | 0.003997 | 0.000684 | 0.907 pp | 0.260 pp |
| 0841 | 0.004895 | 0.000996 | 1.246 pp | 0.159 pp |
| 0306B | 0.004373 | 0.001357 | 0.556 pp | 0.160 pp |
| 0846B | 0.009075 | 0.001185 | 0.995 pp | 0.155 pp |

All 15,679,236 reference positions from eight windows in [Bench full](https://github.com/praysimanjuntak/onesheet/tree/v0.9.0#bench-full); five readers × three precisions × 718 tiles. ORT 1.32.0 CPU, two threads, batch one. Identical 17-layer input order, 256px tiles, 192 stride with aligned ends, local z-score, sigmoid, Hann blending. Labels only select scored sites and allow skipping tiles without any. Measure absolute differences **before** averaging views, scrolls and models. AP, AUC and FPR keep grouped 16-bit ties. Separate `tp` and `fp` use unrounded scores and per-view thresholds; `fixed_tp` and `fixed_fp` reuse that view's FP32 threshold.

**Outside Mini context**: exclude every scored site touched by a tile that intersects its original Mini crop. On the remaining 14,373,501 sites (seven views, all four scrolls), the AP gap was **0.005977 → 0.001149**. The ec view had no remaining sites. This doesn't rule out 3D overlap across meshes. Not a blind test, a speed result or a claim about legibility.

![ink_9um on four regions chosen from reference support only](results/field.png)

The four examples maximize minority-label count outside Mini context, ties by view ID then row and column. [Native locations](results/field-examples.json). The **largest static AP loss**, selected afterwards, was Argus V3 on 0846B. At 563,121 TP, static added 54,318 FP and DynConv still added 7,737 relative to FP32.

![Post hoc highest full-view AP loss](results/field-worst.png)

`data/field/<reader>/<sid>.npy` is float32 [3,N], in FP32 / static / DynConv order, raster order of nonzero labels in `data/bench/labels/<sid>.npy` (1 blank, 2 ink, 0 ignored). Sorted scores would destroy alignment. These are **evaluation only**. Code MIT; derived data CC BY-NC 4.0. See [LICENSE](LICENSE). [Archie Fox](https://discord.com/channels/1079907749569237093/1583629269102497884/1584398500152610897) developed the fix. [Jamie](https://discord.com/channels/1079907749569237093/1583629269102497884/1584634804723515565) independently checked the earlier Mini result. Their tests were not this full-window study. [Upstream code using OneSheet](https://github.com/archie-fox/vesuvius-lite/blob/v0.6.0/vesuvius_lite/bench.py#L47-L58) · [Upstream comparison](https://github.com/archie-fox/vesuvius-lite/blob/v0.6.0/README.md#benchmarks-dynconv-int8--independent-community-replication).
## Reproduce one CPU chip

[Download the chip](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-chip.zip), unzip, then run inside `onesheet-chip` (Python 3.12+):

~~~bash
shasum -a 256 -c SHA256SUMS
uv run --no-project --with numpy --with onnxruntime==1.32.0 python portable_check.py
~~~

Tests the old static and new DynConv `ink_9um` CPU exports. Downloads **two** pinned graphs from Hugging Face into memory unless already in `models/` as `ink_9um_int8_qdq.onnx` and `ink-9um-int8.onnx`. No PyTorch, account, scan download or upload. The chip contains a single normalized CT tensor, not a trained model. Report your CPU, OS, ORT version and output JSON. Different counts are useful; this is not a pass/fail threshold.

PHerc0841 `20260220213127`, native row 2944, column 2752. The largest AP loss in [the old Mini comparison](https://github.com/praysimanjuntak/onesheet/tree/v0.9.0#fp32-and-int8-pairs), deliberately **not** representative. Exactly 25,556 of 31,945 ink pixels recovered in every recorded run. False positives out of 33,591 annotated blanks at each map's own threshold:

| CPU | FP32 ONNX reference | Old static | Old static, optimizations off | DynConv |
|---|---:|---:|---:|---:|
| Intel i7-14700 | 8,097 | 12,101 | 10,589 | 8,081 |
| Apple M2 | 8,097 | 10,552 | 12,113 | 8,037 |

![Matched-recall decisions on the same PHerc0841 chip](results/portable.png)

Do **not** reuse the FP32 threshold blindly. On Intel the same FP32 cutoff gave DynConv 389 **more** true positives and 323 **more** false positives. On M2 those changes were +525 and +437. See the [full operating points](https://github.com/praysimanjuntak/onesheet/tree/v0.10.0/results/portable.csv). No inference here about Greek letters or the speed of an export. Vesuvius Challenge CT and annotations; ScrollPrize model; exports and DynConv fix by archie-fox. Code MIT, derived data CC BY-NC 4.0, full credits in [LICENSE](LICENSE).

## Cross-host replay

[Portable](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-portable.zip) contains the chip kit plus both hosts’ raw probability maps for all eight Mini crops and the four-code experiment. For CPU-only offline replay in `onesheet-portable`:

~~~bash
shasum -a 256 -c SHA256SUMS
uv run --no-project --with numpy python portable_score.py
uv run --no-project --with numpy python portable_swap.py score
~~~

[Plan](https://github.com/praysimanjuntak/onesheet/blob/5af6801a1903e953c1221e471b0f18f7cffb9988/portability_protocol.json) · [All measurements](results/portable.csv) · [Checksums of input bytes and graphs](results/portable-inputs.json). Both hosts used ONNX Runtime 1.32.0, CPU only, two threads and batch 1. Mean absolute cross-host probability difference on labeled pixels, averaged over 40 maps: **0.000000059 FP32, 0.00598 static, 0.00201 DynConv**. Also included: 7-bit exports for two models and a static no-optimization control for `ink_9um`. Neither host tests pre-VNNI x86 hardware.

**What changed on the stress chip?** An exploratory test, not part of the full-window decision. With graph optimization disabled, just **4 of 2,097,152** codes differed at the first quantizer. Each differed by one. On both CPUs, giving the remaining graph the Intel codes produced 10,589 FP; giving it the Apple codes produced 12,113. Each original host's unchanged codes exactly reproduced its local logits. For the two observed vectors, maximum logit disagreement between hosts was 1.2e−6. Mixing codes produced host differences of up to 676 FP. This does **not** establish why switching on optimization changes results.

To test the same 16 combinations on **one** CPU, download [the old static graph](https://huggingface.co/archie-fox/vesuvius-lite-onnx/resolve/1539a2f1ebe7d7a277e7c55a93c06a648fa9e398/ink_9um_int8_qdq.onnx) as `ink_9um_int8_qdq.onnx` in the extracted directory. The script checks its SHA-256 before loading it. No PyTorch or second computer needed:

~~~bash
uv run --no-project --with numpy --with onnx==1.24.0 --with onnxruntime==1.32.0 python portable_swap.py local --model ink_9um_int8_qdq.onnx
~~~

Mask 0 uses Intel codes, mask 15 Apple codes. Bit 0 flips the first differing site in row-major order. The **injected** Intel range was 10,416–13,272 FP, not a range of naturally observed deployments. [All 16 combinations](results/portable-swap.json) · [224 quantizers](results/portable-trace.json).

**Were these four locations special?** On Intel with optimization off, perturb four activations just before quantization by one static step each, preserving the signs. Over 32 random sets of locations, the median absolute change at 25,556 TP was **1,221 FP static / 212.5 DynConv / 1 FP32**. Restricting the sites to the four affected channels gave 1,418 / 187 / 0.5. At the observed positions the pre-rounding perturbation changed the static count by 1,069, not the 1,524 from directly replacing the four integer codes. These are [seeded sensitivity checks](results/portable-noise.json) on one extreme crop, not an estimate over scrolls.
In those 32 global draws, FP counts ranged from **10,529 to 13,680** for static, **7,787 to 8,586** for DynConv and **8,096 to 8,099** for FP32. Every static draw exceeded the largest DynConv count. DynConv is still sensitive: its slightly lower natural FP counts on this chip do not establish an improvement over FP32.
## Fusion training data

[Download Fusion](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-fusion.zip). Train a combiner on 341 PHerc0814 centers **without** running the five ink readers yourself. This is the training split only. For the underlying CT see [Halo](https://github.com/praysimanjuntak/onesheet/tree/v0.9.0#halo-training-data). [Frozen experiment](https://github.com/praysimanjuntak/onesheet/blob/00e096f55126f44377fb1aaa16e439c85d353268/fusion_protocol.json) · [Transfer results](https://github.com/praysimanjuntak/onesheet/blob/v0.10.0/results/fusion.json).

In `onesheet-fusion`, verify the archive and refit the two coefficient vectors offline:

~~~bash
shasum -a 256 -c SHA256SUMS
uv run --no-project --with numpy python fusion.py fit
~~~

`data/fusion/train.npz` has `prob` float32 [341,5,128,128], `readers` in channel order, `sid`, native top-left `origin_yx`, and uint8 `single` and `dual` masks [341,128,128]. **0 ignore, 1 blank, 2 ink.** These are aligned pseudo-labels, not new handwriting annotations. Use segment and spatial blocks, not random pixels, for any exploratory split. Never fit to the Field references.

Each mask supplies **790,668 ink and 1,557,686 blank** sites, matched by center and class. Using agreement with the second, finer scan changes which 909,501 sites are retained (702,217 blank, 207,284 ink) relative to sampling the same counts from the single scan. The masks share 1,438,853 labeled positions; none flips class. This tests selection, not a change in label budget.

Each reader saw one 17×256×256 CT input, with the central 128² probabilities retained. For each center we use every ink-minus-blank pair via its exact first and second moments. `data/fusion/moments.npz` stores those small matrices. Fit nonnegative ridge coefficients with equal center weights and normalize to sum to one. There is no per-scroll adjustment or teacher at application time.

To apply either experimental vector, put five aligned, equally sized 2D probability arrays (float in [0,1] or uint16 on the full 0–65535 scale) in `my_maps/`, named `argus_v3.npy`, `reader_v3.npy`, `reader_v4.npy`, `scribble_pu.npy`, `ink_9um.npy`. Use the DynConv exports in `field_protocol.json`. Output must be a new path:

~~~bash
uv run --no-project --with numpy python fusion.py apply my_maps dual.npy --arm dual
uv run --no-project --with numpy python fusion.py apply my_maps single.npy --arm single
~~~

Five reader passes cost more than one. The released weights are for comparison; the two-scan rule alone is not a reason to use them. Code MIT, data and fitted coefficients CC BY-NC 4.0. Full credits in [LICENSE](LICENSE).
## Shift training and evaluation

**Keep stock Argus V3.** [Shift](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-shift.zip) includes the 33-parameter ink heads, per-crop training statistics, all 56 evaluation score vectors and their references. [Protocol](https://github.com/praysimanjuntak/onesheet/blob/2d33d6d232ba4fb14b7f63f0667c3b2a9b522141/shift_protocol.json) · [Results](results/shift.json) · [Every view](results/shift.csv).

Run in `onesheet-shift`. Score first; fitting overwrites just the coefficients. Extraction and inference are unnecessary for either command.

~~~bash
shasum -a 256 -c SHA256SUMS
uv run --no-project --with numpy python shift_score.py
uv run --no-project --with numpy python shift.py fit
~~~

All 341 PHerc0814 Halo centers, 384px CT context, two augmentation seeds. Freeze the encoder and decoder. Solve a ridge correction of the final 32 weights and bias, preserving stock logits on ignored positions. Compare the matched uncertainty and finer-scan masks, then add the **difference** of their corrections to stock. This last head was the registered candidate. The original Argus training already included PHerc0814. The new fit never sees the four evaluation scrolls.

Mean AP change on PHerc0841 and PHerc1447: **−0.0000150** (42), **−0.0000157** (137). The stock output matched all eight v0.9 Argus map hashes. This is the native 384px FP16 protocol, not the 256px CPU test. For a research comparison only, merge into a fresh copy of the [pinned checkpoint](https://huggingface.co/ruiconte/argus-v3/resolve/dc8eaad65adda3722a8c57d93fb5cb98811e845b/argus-v3.pth):

~~~bash
uv run --no-project --with numpy --with torch python shift.py merge argus-v3.pth difference-42 experiment.pth
~~~

Do not train on the evaluation maps. Code MIT; derived data and fitted heads CC BY-NC 4.0. See [LICENSE](LICENSE).
## Rebuilding v0.10 from upstream models

Use a disposable [source checkout](https://github.com/praysimanjuntak/onesheet/tree/v0.10.0) for fresh inference, not a replay directory. Run from its root. Keep untouched checksums and score files elsewhere. Use the pinned repositories and **only trusted local inputs**. Rebuilding replaces results. We used Python 3.14, PyTorch 2.15.0, NumPy 2.5.4, ONNX 1.24.0 and ONNX Runtime 1.32.0. Set up the v0.9 [Bench full](#bench-full) CT and labels under `data/bench/` including `cases.json`. Download the [pinned Lite model definition](https://raw.githubusercontent.com/archie-fox/vesuvius-lite/f4555af7ad69f00878cbf3ec375d2c2b246b8453/vesuvius_lite/model.py) as `lite_model.py`. The original weights, exports and shared 3D stem are checked before comparison. All model and input hashes are in the protocols or per-reader reports.

~~~bash
cpu() { uv run --frozen --extra train --with onnx==1.24.0 --with onnxruntime==1.32.0 python "$@"; }
for model in argus_v3 reader_v3 reader_v4 scribble_pu ink_9um; do
  cpu field_infer.py "$model"
done
cpu field_score.py
cpu field_panels.py field
~~~

For Fusion only, also place the [Halo](#halo-training-data) shards in `data/halo/` and the original and extra [Rescue](#onesheet-rescue) training shards in `data/rescue/train/`. Run `cpu fusion_data.py "$model"` once per model, then `cpu fusion_data.py pack`, `cpu fusion.py fit`, `cpu fusion_score.py`. For the separate Shift trial use Halo, Bench on the same filesystem, the Argus checkpoint in `models/` and the [Halo training setup](#refitting-halo). Run `cpu shift_trial.py check`, `cpu shift_trial.py run --device cuda`, then `cpu shift_score.py --collect` on a matching setup. The reference hashes intentionally reject a different stock map.

For the two-CPU comparison, build once with `cpu portable_build.py`. Transfer the same trusted graphs, `inputs.npz` and `results/portable-inputs.json` to both hosts. On each, from the source root:

~~~bash
(cd data/probe && tar -cf - inputs.npz *.onnx) | cpu portable_run.py "data/probe/$(uname -m).npz"
~~~

Run before creating `trace.onnx`. Bring both outputs back and run `cpu portable_score.py` and `cpu field_panels.py portable`. Optional diagnosis: `cpu portable_trace.py graph` creates the instrumented graph. Pass the same tar stream on both hosts, now containing only `inputs.npz ink_9um-static.onnx trace.onnx` in that order, to `cpu portable_trace.py run > "data/probe/trace-$(uname -m).npz"`. With both traces run `cpu portable_trace.py compare`, `cpu portable_swap.py prepare`, then on each host pipe that identical `data/probe/swap.zip` to `cpu portable_swap.py run --sha DIGEST > "data/probe/swap-$(uname -m).npz"` (replace DIGEST with its SHA-256). Collect both outputs for `cpu portable_swap.py score`. The seeded Intel sensitivity test is `cpu portable_noise.py`. The four-code experiment requires the observed four-site difference, not an arbitrary pair of hardware traces.

For the **supplementary 384px transfer**, also include `data/bench/stock` and `data/bench/argus` from Bench full. On the Field setup with its original checkpoints still in `models/`, run `cpu fusion_native.py` with CUDA available (the three missing native readers only). Then run `cpu fusion_score.py --collect` and `cpu field_panels.py fusion`. See the [native protocol](https://github.com/praysimanjuntak/onesheet/blob/a0adbda5c7294a54860145835bda62c6cfb1d22d/fusion_native_protocol.json). On a different machine, compare metrics rather than assuming bitwise reproducibility. The locked weights can also be used with your own five aligned score maps, without CUDA or torch, as in [Run Fusion on CT](#run-fusion-on-ct).

To rebuild a distribution, use `uv run --frozen python field_bundle.py` with one of `reader`, `chip`, `portable`, `field`, `fusion`, `shift` after generating its data and results. These packages don't include third-party model files.
## Bench Mini

[Download Mini](https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-bench-mini.zip). In the extracted `onesheet-bench-mini` directory, verify the files, then score a supplied prediction with Python 3.12+ and NumPy. No network needed once NumPy is installed.

```bash
shasum -a 256 -c SHA256SUMS
uv run --no-project --with numpy python bench.py data/bench/reader_v4
```

Test your own model by reading the eight `data/bench/ct/<sid>.npy` arrays, each `uint8 [17,256,256]`, in the supplied order. Write one `256×256` ink score map per chip to `my_maps/<sid>.npy`. Use floats in [0,1], uint8 or uint16. Higher means ink. Run `uv run --no-project --with numpy python bench.py my_maps`. Grayscale 8/16-bit PNGs also work with `--with pillow`. Use **one** file per view. References in `data/bench/labels` are 0 ignored, 1 blank, 2 ink. Do not train on these views.

Mini is a **smoke test**, not a leaderboard. It deliberately favors mixed-class chips: for each view we chose the central 256² crop of the 384² test tile with the most minority-class labels, breaking ties by row then column. That gives 225,890 ink positions out of 481,354 scored. `cases.json` in `data/bench` records native origins and offsets into the full windows. These are a subset of Bench full, not extra labels.

| Supplied folder in `data/bench` | AP | ROC AUC | Blank FPR at ≥80% recall |
|---|---:|---:|---:|
| `argus_v3` | 0.90720 | 0.90957 | 16.46% |
| `reader_v3` | 0.88688 | 0.89418 | 19.61% |
| `reader_v4` | 0.89849 | 0.90071 | 15.78% |
| `scribble_pu` | 0.81885 | 0.85202 | 25.46% |
| `ink_9um` | 0.74716 | 0.71904 | 48.28% |

[Fixed protocol](https://github.com/praysimanjuntak/onesheet/blob/146c7491b629c426d04a22a018af8a5f1528ab08/bench_protocol.json) · [Every view](results/bench-lite.json). These are our runs of [archie-fox's vesuvius-lite exports](https://huggingface.co/archie-fox/vesuvius-lite-onnx/tree/1539a2f1ebe7d7a277e7c55a93c06a648fa9e398), **not** an independent evaluation of OneSheet by the model authors. One CPU call per chip, 17 supplied layers, per-chip z-score, sigmoid, no direction search or antiflood. No claim of unseen data or of quantization loss. Model-specific orientation and preprocessing can matter. Average views within each scroll, then weight scrolls equally.

![Every Mini chip and model, scores stretched for display only](results/bench-mini.png)

Optional: rerun inference in a disposable copy with `uv run --no-project --with numpy==2.5.4 --with onnxruntime==1.32.0 python bench_lite.py`. This downloads five checksum-pinned ONNX exports unless present under `models/`, and replaces the score maps and JSON. Runtime and hardware can change scores slightly. Source credits: Vesuvius Challenge, Youssef Nader, Vincent Lemonnier and contributors, ruiconte, Domenico Russo, ScrollPrize and archie-fox. See [LICENSE](LICENSE) for MIT code and CC BY-NC 4.0 data and scores.

## FP32 and INT8 pairs

[Download the standalone pairs kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-bench-pairs.zip). Includes **all of Mini** plus the original models' 40 FP32 maps and one extra ONNX FP32 control. You don't need the separate Mini download. In the extracted `onesheet-bench-pairs` directory:

```bash
shasum -a 256 -c SHA256SUMS
uv run --no-project --with numpy python bench_precision.py
uv run --no-project --with numpy python bench_onnx.py
```

I used the same eight 256² CT chips and 17-plane order for all five [public Lite exports](https://huggingface.co/archie-fox/vesuvius-lite-onnx/tree/1539a2f1ebe7d7a277e7c55a93c06a648fa9e398) and their original checkpoints. [Comparison plan and weight pins](https://github.com/praysimanjuntak/onesheet/blob/main/src/bench/bench_precision_protocol.json) fixed after the INT8 run and before FP32 inference. CPU only, per-chip z-score, raw sigmoid maps, no TTA, antiflood or direction search. Each FP32 folder has the corresponding Mini name with `_fp32` appended. Equal weight per scroll, averaging views within each. AP change = ONNX Runtime INT8 minus PyTorch FP32.

| Reader | FP32 AP | INT8 AP | Mean change | Worst chip change |
|---|---:|---:|---:|---:|
| Argus V3 | 0.90859 | 0.90720 | −0.00140 | −0.00736 |
| Reader V3 | 0.88882 | 0.88688 | −0.00193 | −0.00900 |
| Reader V4 | 0.90253 | 0.89849 | −0.00405 | −0.01981 |
| Scribble PU | 0.82179 | 0.81885 | −0.00294 | −0.01269 |
| ink_9um | 0.75110 | 0.74716 | −0.00394 | −0.03845 |

[All 40 paired scores, correlations and errors](results/bench-precision.json) · [All images with shared contrast within pairs](results/bench-precision.png). INT8 AP decreased on 25 of 40 pairs. This is a deliberately class-enriched diagnostic, not an estimate of average deployment loss. The comparison changes both precision and runtime. It measures agreement with annotations, not the legibility of Greek text.

**Where correlation misleads.** The largest AP loss was `ink_9um`, PHerc0841 `20260220213127`, native top left (2944, 2752). I selected it after scoring and exported an additional FP32 ONNX control. In the same CPU runtime, FP32 AP was 0.85827 vs INT8 0.81983. At 25,556 of 31,945 ink pixels found, FP32 marked 8,097 background pixels as ink and INT8 marked 12,101 of 33,591. This uses raw, unrounded probabilities and a per-map 80% recall threshold. Both FP32 implementations gave the same counts. It is a reproducible stress case, not a claim that all INT8 models fail. [Thresholds and third control](results/bench-onnx.json).

![Same-runtime false positives, including added and removed calls](results/bench-errors.png)

Optional inference in a fresh copy: place the [pinned model definition](https://raw.githubusercontent.com/archie-fox/vesuvius-lite/f4555af7ad69f00878cbf3ec375d2c2b246b8453/vesuvius_lite/model.py) at `lite_model.py`. Download the five `checkpoints` URLs from `bench_precision_protocol.json` and the five `<name>_int8_qdq.onnx` exports from the pinned Hugging Face revision into `models/`, keeping each basename. Both `ink_9um` seeds are named `step-075000.pth`; only **seed 42** matched all three unquantized 3D convolution tensors in the export. We verify checksums and strict state dictionaries and never load unrestricted pickle. `bench_precision.py --infer` requires CPU PyTorch; `bench_onnx.py --export` also requires ONNX and ONNX Runtime. Original runs: PyTorch 2.15.0, ONNX 1.24.0, ONNX Runtime 1.32.0, NumPy 2.5.4. The FP32 export uses the same legacy opset-18 exporter as Lite. No weights bundled. See [LICENSE](LICENSE) for the authors and data terms.

## Bench full

[Download the full evaluation kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-bench.zip). Eight 17-plane native CT windows, their registered reference masks, tile coordinates, stock Reader V3 and Argus V3 predictions. **Evaluation only.** No private material, whole volumes, external weights or GPU needed for scoring. These previously studied public references are not a blind or official prize test.

```bash
cd onesheet-bench
shasum -a 256 -c SHA256SUMS
uv run --no-project --with numpy python bench.py data/bench/stock
uv run --no-project --with numpy python bench.py data/bench/argus
```

For your own reader, input `data/bench/ct/<sid>.npy` as `uint8 [17,H,W]` without reversing it. `data/bench/cases.json` gives shape, native row/column origin, provenance and local `[y,x]` inference tiles. Predict **one map at the original H×W** for each of the eight IDs. Save `my_maps/<sid>.npy` with finite probabilities in [0,1] or uint8/uint16 scores, higher meaning ink. No padding or abstention on labeled pixels. Use `uv run --no-project --with numpy python bench.py my_maps`. For grayscale PNG use `--with pillow` too. Labels in `data/bench/labels` are 0 ignored, 1 blank and 2 ink.

| Full-window baseline | AP | ROC AUC | Blank FPR at ≥80% recall |
|---|---:|---:|---:|
| [Reader V3](results/bench-stock.json) | 0.77082 | 0.88566 | 19.99% |
| [Argus V3](results/bench-argus.json) | 0.78347 | 0.89570 | 17.16% |

15,679,236 supervised positions including 3,699,981 ink. Some views overlap. The scorer scales uint8 by 257, rounds probabilities to uint16, keeps ties intact and uses every nonzero reference position. It averages views within each object and gives each object equal weight. Per-view recall thresholds describe the curve; they are not a deployable threshold. Both baselines used 384px tiles, 192 stride with edge alignment, floored Hann blending and no test-time augmentation. The footprint and prevalence differ from Mini. Do not compare their AP values directly.

References: Vesuvius Challenge PHerc0841 20260918 supervision ∩ validation on three registered meshes, [Youssef Nader's PHerc1447](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317) w058/w060 refined masks, and [Vincent Lemonnier and contributors](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels/tree/e5db4e3708dcc9d2377953e48ec13173981775a6) `role=reference` PHerc0306B retracings and PHerc0846B hand strokes with valid geometry. Layers: 0841 6–22, 1447 20 down to 4, 0306B 2–18, 0846B −8 to +8 along normals. Some sources use model assistance; upstream reader exposure is unknown. Stock predictions credit Domenico Russo and ruiconte. See [LICENSE](LICENSE) for MIT code and CC BY-NC 4.0 data and scores.

## Halo training data

[Download Halo](https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-halo.zip). Use this pack for training, not the benchmark. All **341** PHerc0814 Rescue centers whose eight neighbors also pass the original mesh and split checks. Real 384×384 CT at 9.362 µm, 17 layers (6–22). The two supervision masks are bit-identical to their 128×128 Rescue originals. Surrounding pixels are **context only**, never blank targets.

```python
from halo import load, window

d = load("20250929040153")  # one of three NPZ shards
ct = window(d, 0)  # uint8 [17,384,384]
y = d["opposing_fine"][0]  # uint8 [128,128], aligned with ct[:,128:256,128:256]
use, ink = y != 0, y == 2
print(d["origin_yx"][0], use.sum(), ink.sum())
```

Run in `onesheet-halo` with Python 3.12+ and NumPy. Verify `shasum -a 256 -c SHA256SUMS`. `results/halo-data.json` lists the three segment IDs, sources, checksums and counts. The 1,228 unique **mesh-local** 128px tiles include 563 added context tiles. `tiles[i]` indexes a 3×3 grid in `ct`; `tile_yx` gives native tile origins, `origin_yx` the top left of each supervised center, and `bounds_zyx` the per-tile half-open CT boxes including interpolation and depth support. All boxes lie below z=3712. Windows and meshes overlap; hold out whole objects. No claim about unseen upstream teacher data.

Use `uncertain` or `opposing_fine` separately. Both retain 436,954 ink and 4,544,834 blank calls (4,981,788 total) at matched counts per center. Zero means ignore. One removes V4 calls closest to its threshold, the other those most strongly contradicted by the registered 2.399 µm score. They exchange 385,266 positions per arm; they never flip a class. The 149 centers with no retained ink stay in both arms. These are pseudo-labels, a subset of v0.8, **not additional manual labels**.

![Three median exchange examples, center CT and matched masks](results/halo.png)

[Split and protocol](https://github.com/praysimanjuntak/onesheet/blob/main/src/rescue/halo_protocol.json) · [Source and bounds](results/halo-data.json). Vesuvius Challenge meshes, scans and fine ink scores; Domenico Russo for Reader V3/V4, ruiconte for Argus V3, Thomas and Chicoineau for the mapping convention. [LICENSE](LICENSE): MIT code, CC BY-NC 4.0 derived data.

## Halo Reader V3 trial

[Download all eight adapters, masks and supervised predictions](https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-halo-reader.zip). **Keep stock Reader V3.** We tested whether a mismatch in CT context explained the v0.8 fine-tune loss. In a [fixed two-seed experiment](https://github.com/praysimanjuntak/onesheet/blob/e079fc1961827726141a07278f430a1e7e925c06/halo_protocol.json) we changed only input size and V4 filter on the same 341 centers. Median/MAD normalization uses the supplied field of view; both the supervised loss and stock-logit anchor use the center only. Each run starts at stock, freezes the encoder and updates the decoder and ink head for 86 steps. No checkpoint selection.

| Mean AP | Stock | 128 uncertain | 128 fine opposition | 384 uncertain | 384 fine opposition |
|---|---:|---:|---:|---:|---:|
| 0841 | 0.75302 | 0.74699 | 0.74968 | 0.74734 | 0.74916 |
| 1447 | 0.67088 | 0.66122 | 0.66329 | 0.65821 | 0.66041 |
| 0306B | 0.89958 | 0.90153 | 0.89961 | 0.90459 | 0.90276 |
| 0846B | 0.75980 | 0.73496 | 0.73907 | 0.73827 | 0.73970 |
| Equal scroll | 0.77082 | 0.76117 | 0.76291 | 0.76210 | 0.76301 |

Using the filtered labels, 384 minus 128 AP was +0.00450 at seed 42 and −0.00430 at seed 137. Only two of four objects improved on average. **Both the context and replacement criteria failed.** Filtering beat uncertainty on equal-scroll AP in each size × seed comparison (+0.00010 to +0.00240), not on every view. The eight stock maps reproduce v0.8 byte for byte. Views may overlap; these are descriptive results on previously examined references.

Replay with NumPy in the extracted `onesheet-halo-reader` folder. No CT, weights download, GPU or Villa needed. Scores in `data/halo/scores` are row-major on nonzero reference pixels. Verify before regenerating reports.

```bash
shasum -a 256 -c SHA256SUMS
uv run --no-project --with numpy python halo_score.py
```

[Every view and seed](results/halo.csv) · [Decisions, FPR and AUC](results/halo.json) · [Training traces](results/halo-fit.json). To merge one experimental adapter with [stock Reader V3](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46), use `uv run --no-project --with numpy --with torch python v3_reader.py --base reader-v3.pth merge data/halo/adapters/384_opposing_fine-42.pt merged.pth`. See the [source checkout](https://github.com/praysimanjuntak/onesheet/tree/v0.9.0#refitting-halo) to repeat training. Credits in [LICENSE](LICENSE); code MIT, derived data and adapters CC BY-NC 4.0.

## Refitting Halo

In a fresh v0.9.0 source checkout, extract Halo and Bench full as sibling folders. Use the [same Villa checkout, base weights and `reader` shell function as v0.8](#merge-or-refit). The first two links below assume the kits are next to the checkout on the same filesystem. The test arrays are hard-linked, not copied. Use a separate copy of the code for fitting as it overwrites reports.

```bash
mkdir -p data
ln -s ../../onesheet-halo/data/halo data/halo
ln -s ../../onesheet-bench/data/bench data/bench
uv run --frozen bench_data.py --restore
reader halo_trial.py check
reader halo_trial.py run
uv run --frozen halo_score.py --collect
```

To regenerate the training pack instead, copy `data/rescue/{train,v4}` from the full v0.8 Rescue kit and run `uv run --frozen --extra train halo_build.py` before fitting. It fetches verified meshes and 563 missing public CT tiles. `bench_data.py` without `--restore` rebuilds Bench after inference with `data/duet/argus/maps` from the [v0.8 BlankCheck pack](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-blankcheck.zip). `bench_lite.py` runs inside Mini, not on full windows.

## OneSheet Rescue

**`onesheet-rescue.zip`** contains 17-layer CT, registered score maps from five sources, three choices of training mask, sparse native 3D targets, reference crops, weights, code and results. **`onesheet-rescue-targets.zip`** contains only the native masks, their Zarr converter, the three STOS sets and supporting metadata. Verify `SHA256SUMS` after extraction. All inputs are public. These are derived training targets, not new hand tracings.

![One example from each training stratum](results/rescue-examples.png)

### Start with the paired V4 masks

From the extracted `onesheet-rescue` folder, load one file at a time. For either target, compute your ink loss only where the mask is nonzero. Train two copies with the same initialization, CT, augmentation and steps. Do not use any teacher scores as input to a CT-only detector.

```python
from pathlib import Path
import numpy as np

root = Path("data/rescue")
for path in sorted((root / "train").glob("*.npz")):
    with np.load(path) as chip, np.load(root / "v4" / path.name) as masks:
        np.testing.assert_array_equal(chip["origin_yx"], masks["origin_yx"])
        x = chip["ct"]                            # uint8 [N,17,128,128]
        baseline = masks["uncertain"]             # drop least certain V4 calls
        filtered = masks["opposing_fine"]         # drop calls opposed by 2.399 um
        use, ink = filtered != 0, filtered == 2   # 0 ignore, 1 blank, 2 ink
        assert x.shape[:1] + x.shape[2:] == use.shape
```

Both V4 variants retain **17,295,156** labels (1,598,699 ink; 15,696,457 blank) from 19,416,063 eligible proposals. They differ in *which* 1,374,968 positions per arm are kept. The more selective `chip["target"]` uses two finer scans instead of V4. Its **8,508,525** labels (2,931,706 ink; 5,576,819 blank) overlap the V4 set. Do not add these counts together.

Each `train/<id>.npz` holds 96 crops; `train/<id>-extra.npz` holds the rest, all disjoint on that canvas. `origin_yx` is the zero-based upper left. `ct` comes from layers 6 through 22 of the 28-layer 9.362 µm surface render, not an axis-aligned raw volume. `scores` is `[N,3,128,128]` in Reader V3, Argus V3, Reader V4 order. `fine` and `micro` are native-grid samples of 2.399 µm and 1.129 µm L1 ink maps. All are uint8, higher means more ink. A zero score is treated as unavailable, never blank. `conflicts` counts native calls opposite `target` (0–3; −1 unavailable). These are disagreements, not verified reader errors. In the example figure, crops are selected by median two-or-more conflict share per stratum, not readability.

### Which V4 labels should you ignore?

For each 128×128 crop and V4 class separately, count unanimous native calls contradicted by a confident fine score. That count sets the number of labels to drop. **Don't just remove those unanimous conflicts.** For V4 blank, drop the *highest* registered fine scores first. For V4 ink, drop the *lowest*. The control instead removes V4 scores nearest 127.5. Both keep the original V4 call or ignore it; neither flips a label. Ties use row-major order. For your own aligned uint8 maps, `rescue_v4.filter_v4(np.stack([v3, argus, v4, fine]), ct.any(axis=0))` returns the two 128² masks in control, filtered order.

On 296 public CT crops (4,427,954 annotated pixels) the first comparison restricts every queue to the annotated footprint **before** ranking, without seeing the reference class. Same budget in every crop and predicted class. Entries are **wrong V4 calls removed**, so larger is better. These numbers count pixels, not distinct letters or minutes saved.

| View | Removed | V4 uncertainty | All three vs fine | Other native scores | Absolute V4–fine gap | Fine opposition |
|---|---:|---:|---:|---:|---:|---:|
| [0009B · 125754](results/rescue-review-20250919125754.png) | 15,620 | 7,802 | 8,138 | 9,411 | 8,820 | 10,083 |
| [0841 · 213127](results/rescue-review-20260220213127.png) | 62,760 | 32,108 | 33,573 | 38,977 | 42,533 | 46,359 |
| [0841 · 214732](results/rescue-review-20260220214732.png) | 59,990 | 32,984 | 41,137 | 36,160 | 45,107 | 47,102 |
| [0841 · 022814](results/rescue-review-20260221022814.png) | 66,150 | 16,017 | 20,926 | 18,477 | 22,364 | 23,879 |

[9B discovery protocol](https://github.com/praysimanjuntak/onesheet/blob/main/src/rescue/rescue_review_protocol.json) · [0841 replication plan](https://github.com/praysimanjuntak/onesheet/blob/main/src/rescue/rescue_replication_protocol.json) · [All tile counts](results/rescue-review.csv) · [Reference coverage, uniform control and paired intervals](results/rescue-review.json). The simpler fine-score rule won on 9B; the follow-up kept it fixed for all three 0841 views. These are previously studied public references, not a private test. The three 0841 views may overlap. The 95% intervals resample paired tiles **within** views, not scrolls. The pictures show the largest queue in each direction regardless of accuracy, including failed examples.

At a budget of 204,520 exclusions, fine opposition removed 127,423 incorrect calls versus 88,911 for uncertainty. **6.37% fewer errors remained** (565,621 vs 604,133 at 4,223,434 retained), not a 43% reduction in model error. Of the 38,512 extra errors removed, 33,921 were blank labels on annotated ink. The filter also discards 77,097 reference-correct labels. It is not an automatic correction or a substitute for annotation. This comparison is for users retaining V4 labels; it does not establish superiority to training directly on the fine teacher.

**When annotations are hidden from selection entirely**, filtering all CT-visible positions before scoring still lowers the observed error rate on all four views: 9.98→9.71%, 11.79→10.77%, 20.33→18.76%, 16.03→15.32% in table order. Full-tile budgets match but intersections with annotations differ slightly: [counts and coverage](results/rescue-v4-transfer.csv). Both comparisons use the public 20260918 supervision ∩ validation masks registered to native resolution. Reader V4 and the fine maps are public releases, and the upstream training and annotation processes may be correlated. These are not optical ground truth.

### Two finer scans and sparse native training

The alternatives are designed for different uses. A dual-scan label requires fine ≥128 and micro ≥130 for ink, or 1–64 and 1–40 for blank. Everything else is ignored. Matching the centers on a grid-20 mesh shifts the sample from a plain resize; see [projection](https://github.com/praysimanjuntak/onesheet/blob/main/src/rescue/rescue_sources.py) and [protocol](https://github.com/praysimanjuntak/onesheet/blob/main/src/rescue/rescue_protocol.json). For the L1 map, the half-cell offset is halved. We require complete, locally continuous mesh quads and a full ±8-layer footprint below z=3712. The 1,187 eligible tiles initially have ≥128 ink and ≥512 blank targets; 8,937 targets were subsequently removed where all 17 CT samples were zero. Only the 288 compact tiles (half high-disagreement, half uniform from the remainder on each mesh) enter the sparse training arms. No random split between adjacent chips: the meshes can cover the same sheet.

On five PHerc0139 references the paired rule kept 2,038,137 of 5,023,011 annotated pixels. One view had no usable micro scores. On the other four it made **175,961 errors vs 193,272** for top single-scan confidence at the same tile/class quotas and 254,072 expected for uniform selection. All four improved, but only 459,322 of 1,914,370 annotated ink pixels survived as correct ink. Of the errors, 150,079 were missed ink. On 1,806,707 jointly retained positions registration reduced disagreements from 141,926 to 137,484. This is a check on the label rule, not on CT depth. [Every view](results/rescue-reference.csv) · [Matched images](results/rescue-reference.png).

### Training experiments, including failures

Both experiments use the same 281,617 positions **per arm by count**, not necessarily the same positions. Quotas match per chip and class. They compare single-scan, two-scan and disagreement-enriched supervision, **not** the subsequent paired V4 filtering experiment.

* [CPU CT model](https://github.com/praysimanjuntak/onesheet/blob/main/src/rescue/rescue_ct_protocol.json): two seeds, identical CT and transforms, 12 epochs. Across 9B and 0841 the equal-object AP was 0.2643 single-scan, 0.2618 two-scan and 0.2586 hard. Close to chance. [All seeds](results/rescue-ct.csv) · [Results and paired tile intervals](results/rescue-ct.json) · [Examples](results/rescue-ct.png).
* [Reader V3 + Argus calibration](https://github.com/praysimanjuntak/onesheet/blob/main/src/rescue/rescue_protocol.json): eight whole views across PHerc0841, 1447, 0306B and 0846B. Equal-scroll AP was 0.7177 two-scan vs 0.7348 single-scan, 0.7369 hard, 0.5566 shuffled and 0.7842 for the raw mean. No recommended replacement. [All scores](results/rescue-transfer.csv) · [Decision](results/rescue-summary.json) · [Side by side](results/rescue-transfer.png).

### Offline replay

From `onesheet-rescue`, with [uv](https://docs.astral.sh/uv/). Install the locked environment once. No network, GPU, external checkpoint or whole-scroll download needed for replay. The original checksums apply **before** regenerating outputs.

```bash
shasum -a 256 -c SHA256SUMS
uv sync --frozen --extra train --extra test
uv run --no-sync --offline python verify_rescue.py
uv run --no-sync --offline python rescue_review.py
uv run --no-sync --offline python rescue_v4.py evaluate
uv run --no-sync --offline python rescue_reference.py
uv run --no-sync --offline python rescue_ct.py predict
uv run --no-sync --offline python rescue_ct_score.py
uv run --no-sync --offline python rescue_score.py
uv run --no-sync --offline python -m pytest -q test_rescue.py
```

To rebuild training targets run `rescue_v4.py train` and `rescue_targets.py`; to refit the two studies run `rescue_ct.py train` before `predict` and `rescue_reader.py fit` before `rescue_score.py`. `rescue_panels.py` recreates the training figure. `data/rescue/test/` contains held-out CT, labels, four registered maps per view (`*-review.npz`) and five matched queues (`*-flags.npz`, 0 unselected, 1 V4 blank, 2 V4 ink). `data/rescue/reference/` is PHerc0139 evaluation only. Never mix these views or the older 9B training pack into this experiment. The nested v0.7 PHerc0814 NPZ is for the coordinate overlap check only.

Optional online reconstruction: in a fresh copy, `rescue_sources.py train` then `rescue_data.py` rebuild registered maps and masks using the included CT cache. `rescue_sources.py reference` then `rescue_reference.py --prepare` rebuild the PHerc0139 comparison. `rescue_test_data.py` and `rescue_review.py --prepare` rebuild test inputs from the published surface volumes and ink maps. The CT builders reuse matching cached NPZ files when present. Source map URLs, digests, origins and reference shards are in `results/rescue-manifest.json`, `data/rescue/{test,reference}/sources.json` and `data/rescue/test/review.json`. The calibration replay uses frozen whole-view predictions from [Reader V3](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) and [Argus V3](https://huggingface.co/ruiconte/argus-v3/tree/dc8eaad65adda3722a8c57d93fb5cb98811e845b), PHerc0841 team annotations, [Youssef Nader's PHerc1447](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317) and [Vincent Lemonnier and contributors' retracings](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels/tree/e5db4e3708dcc9d2377953e48ec13173981775a6). See LICENSE.

## Rescue training targets

Three PHerc0814 meshes, **alternative targets, not additive counts**. Verify `shasum -a 256 -c SHA256SUMS` in the extracted folder. PNGs are single-channel native canvases: **0 ignore, 1 blank, 2 ink**. Only the eligible crops have labels. File stems and `canvases.csv` give segment identity, CT surface URL, geometry and SHA-256. The default V4 comparison is `data/rescue/v4/opposing_fine` vs `data/rescue/v4/uncertain`, 17,295,156 positions in each. `data/rescue/train` contains the more selective 8,508,525 paired fine-scan labels instead. Select **one** per experiment, never treat missing labels as negatives.

```bash
uv run --frozen canvases.py zarr --folder data/rescue/v4/opposing_fine --output data/filtered
uv run --frozen canvases.py zarr --folder data/rescue/v4/uncertain --output data/control
uv run --frozen canvases.py zarr --folder data/rescue/train --output data/two-scan
```

The converter writes one `inklabels` and one `supervision_mask` Zarr per segment. Only plane 14 of the 28-plane surface canvas is supervised. Output folders must be new. The V4 treatments use the same number of blank and ink calls in each 128² tile. Exclude proposals with missing native or fine scores or no CT. The budget per class is the count of calls where V3, Argus V3 and V4 agree at 128 but the 2.399 µm teacher is strongly opposite (1–64 blank, ≥128 ink). Remove either the most opposed by that teacher or the least certain V4 calls. This is an ignore mask, never flipping labels. The independent two-scan alternative requires fine ≥128 and 1.129 µm L1 ≥130, or fine 1–64 and L1 1–40. These are pseudo-labels. [Full-tile error rates](results/rescue-v4-transfer.csv) and [review counts](results/rescue-review.json) describe public validation on other objects, not a demonstrated reader gain.

**Native 3D alternative:** use one JSON + matching Parquet under `data/rescue/targets/`: `fine` single scan, `consensus` both scans, or `hard` both with half the quota prioritized by disagreement. Each has 281,617 points (136,735 ink), level-zero float ZYX at the mesh surface. Use zero dilation (`--tube-radius 0`), `include_grown=False`; these are not CT-snapped depths. Groups `segment:chip:class` index the first 96 chips per segment in `results/rescue-chips.csv`. `alignment.npz` contains group offsets, per-arm local row/column and unit normals. All copies of rounded voxel collisions were excluded before selection. [2,199 Flywheel block checks](results/rescue-consumer.json) at `2f29a5aef5c02f7e8a62461e997ad97f1f950d03` validated rasterization, not accuracy. With that checkout on `PYTHONPATH`, the full pack can rerun `rescue_targets.py --flywheel`.

The three segment IDs are absent from [Reader v2's manifest](https://huggingface.co/datasets/domenicor046/reader-v2-labels/tree/112fe71eb71bcd382a793f61bb53ab4b18313b47). Of 281,617 consensus anchors, 280,796 lie farther than 3.5 native voxels from the 266,968 PHerc0814 anchors in OneSheet v0.7; 20 round to the same voxel. [Coordinate comparison](results/rescue-checks.json). This does not establish previously unseen text or disjoint input context. Meshes can overlap. Use the half-open native bounds in `results/rescue-chips.csv` to exclude full validation footprints. All training crops are below z=3712 on PHerc0814; do not infer contest eligibility or upstream teacher history from that guard.

Code MIT; derived data, crops and weights CC BY-NC 4.0. Credit the Vesuvius Challenge scan, segmentation and ink teams, Domenico Russo (Reader V3/V4), ruiconte (Argus V3), Thomas and Chicoineau (grid mapping), Vincent Lemonnier and contributors (1 µm convention and retracings) and the reference authors in LICENSE. Do not redistribute without their attribution.

## Reader V3 paired transfer

**Does the V4 filter help a real CT reader?** In a [fixed, single-seed trial](https://github.com/praysimanjuntak/onesheet/blob/12a0dce32a3fc42489c73339ea1dc6eeedbe8d9b/rescue_v3_protocol.json), the filtered labels beat the matched uncertainty control on AP in all five initial views. But **stock Reader V3 was better on both scrolls**. Treat the adapters as experimental controls, not replacements.

We fine-tuned two copies of [Domenico Russo's Reader V3](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) on the 1,187 PHerc0814 CT crops. Same frozen encoder, initial decoder, order, transforms and class budgets. The only difference was which V4 calls were ignored. One pass at 128², seed 42, batch four (last batch three), 297 updates. Inference used CT alone at 384², stride 192, Hann blending. Every stock score map matched the earlier release byte for byte. The trial does not isolate the effect of using 128² instead of 384² for training.

| Object | Stock AP | Drop uncertain V4 | Drop opposed V4 | Stock + difference |
|---|---:|---:|---:|---:|
| 0841 · initial | 0.75302 | 0.74534 | 0.74718 | 0.75380 |
| 1447 · initial | 0.67088 | 0.65975 | 0.66149 | 0.67073 |
| 0306B · separate | 0.89958 | 0.90079 | 0.90070 | 0.89930 |
| 0846B · separate | 0.75980 | 0.72922 | 0.73421 | 0.76372 |

Initial five views: 10,956,211 annotated pixels, AP weighted equally by scroll **0.70255 → 0.70433** versus **0.71195** stock. Blank false positives at ≥80% ink recall: 31.35% → 31.23% versus 29.57% stock. Some 0841 views overlap. Two of the five within-view intervals for the filtered-minus-control AP difference include zero. These are small effects from one run, not independent replications by five teams. [All scores](results/rescue-v3.csv) · [Decision and 512px paired intervals](results/rescue-v3.json) · [Fit trace](results/rescue-v3-fit.json).

![The five initial views, identical displays within a row](results/rescue-v3.png)

### Can the shared update be removed?

After seeing the initial results, we [fixed a separate test](https://github.com/praysimanjuntak/onesheet/blob/98d87161c28d3b3d4481476fc6585b3c9da78feb/rescue_delta_protocol.json). Apply `stock + (opposing_fine − uncertain)` to decoder and ink-head parameters only. No additional fitting, scale search, prediction blending or extra inference cost. This tests a hypothesis, not a way to change the first trial's outcome.

On the 4,723,025 annotated positions on PHerc0306B and PHerc0846B, equal-object AP was 0.83151 vs 0.82969 stock. The difference did **not** pass the requirement to beat stock on both objects. PHerc0846B gained 0.00392 AP (paired 512px interval +0.00133 to +0.00677), but PHerc0306B lost 0.00028. One 0306B crop fits inside a single 512px block, so we give no resampling interval for it. Across both studies the filtered fine-tune beat the uncertainty fine-tune in seven of eight views; it lost on `ec_11_994172024_19_22`. [All eight views](results/rescue-delta.csv) · [Intervals and matched false-positive counts](results/rescue-delta.json).

![Separate 0306B and 0846B test views](results/rescue-delta.png)

An exploratory diagnostic sets a per-view false-positive budget from stock at ≥80% recall. On 0846B, the difference model recovered 2,711 ink pixels that stock missed and lost 2,103 that stock found, with 66 fewer false positives. Across the two 0306B views the net change was −91 ink pixels. These use labeled evaluation curves, **not** a deployable global threshold. Scores use 65,536 levels with ties intact. Intervals use 1,000 paired resamples of 512px blocks within a view with 2,048 score bins. No scroll-population inference.

### Replay the small companion independently

Extract `onesheet-rescue-reader.zip` into a fresh directory. The ZIP includes three decoder adapters, all eight reference masks, supervised uint16 scores and fixed crops. **No training archive, GPU, base weights, Villa or CT download needed for scoring.** Verify before regenerating outputs.

```bash
cd onesheet-rescue-reader
shasum -a 256 -c SHA256SUMS
uv sync --frozen
uv run --offline --no-sync python rescue_v3_score.py
uv run --offline --no-sync python rescue_delta_score.py
```

`data/rescue/reader/scores/<sid>.npz` holds all initial scores in row-major order where the corresponding `*-labels.npy` is nonzero. `delta/scores/` adds the difference column for those five and all four score columns for the other three views. Each NPZ records `models`, `predictions`, `crops` and complete-map `hashes`. Labels 0/1/2 mean ignore/blank/ink. The references are Vesuvius Challenge 0841 supervision ∩ validation, [Youssef Nader's 1447 refined masks](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317) and [Vincent Lemonnier and contributors' reference entries](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels/tree/e5db4e3708dcc9d2377953e48ec13173981775a6). Some are model-assisted. All were studied before in other experiments.

### Merge or refit

To reconstruct a standard checkpoint, download the pinned stock weights and merge one adapter. The base model is not bundled. For the other two, use `data/rescue/reader/adapters/{uncertain,opposing_fine}-42.pt` one at a time.

```bash
uv run --frozen v3_data.py base
uv run --frozen --extra train v3_reader.py merge data/rescue/reader/delta/adapters/delta-42.pt data/rescue-difference.pth
```

For the original paired training, also extract the [full Rescue kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-rescue.zip) next to the companion. Use a separate copy if refitting: this replaces both adapters. For a new fit, don't use the difference script on the new pair; it deliberately requires the published adapter hashes. The online reconstruction of the full test windows needs a few GB of scratch space.

```bash
git clone --filter=blob:none --no-checkout https://github.com/ScrollPrize/villa data/villa
git -C data/villa sparse-checkout set ink-detection vesuvius/src
git -C data/villa checkout 47a9c37f6f8e99afdab47bb46ad425aa726f5dc0
export PYTHONPATH="$PWD/data/villa/ink-detection:$PWD/data/villa/vesuvius/src"
reader() {
  uv run --frozen --extra train --with timm==1.0.31 --with torchvision==0.29.2 \
    --with einops==0.8.2 --with pynrrd --with aiohttp --with opencv-python-headless \
    --with pyyaml --with tqdm python "$@"
}
uv run --frozen rescue_context.py
reader rescue_v3.py predict
uv run --frozen rescue_v3_score.py --collect
uv run --frozen fresh.py
reader rescue_delta.py predict
uv run --frozen rescue_delta_score.py --collect

# Optional original paired training, in a separate copy:
cp -R ../onesheet-rescue/data/rescue/{train,v4} data/rescue/
reader rescue_v3.py fit-predict
uv run --frozen rescue_v3_score.py --collect
```

The paired run used Python 3.14.8, PyTorch 2.15.0+cu132 and NumPy 2.5.4. The code defaults to CUDA; use `--device cpu` on either reader script for full precision. `rescue_delta.py build` reconstructs the third adapter from the original pair and stock. Scoring requires the same stock and matched maps for the diagnostic views across both inference passes. Predictions can vary across software and hardware. Code MIT; derived labels, scores, images and adapters CC BY-NC 4.0. See LICENSE. AI assisted with implementation, experiments and visual checks.

## BlankCheck: which blank labels hide ink?

An **evaluation** kit for surface-label selection. Eight public views, 15,679,236 annotated pixels, two frozen score maps per view. No new annotations, CT downloads, GPU or network access needed to replay after installing the dependencies. These are the same whole views studied with Duet, **not a new blind test**. Keep them out of training and model selection.

Reader V3 proposed 12,925,672 blanks at score < 0.5. Within each 128×128 tile we retained half (rounding down), giving each method the same 6,462,556 slots. The reference class is only used for scoring. A false blank is a selected point marked ink in the reference, not necessarily an entire missed stroke. Dropped blanks are **ignored**, never relabeled as ink. The first numeric column weights views equally within each scroll and then the four scrolls equally. The last column just counts pixels.

| Ordering of the same proposals | Mean false-blank rate | False blanks pooled |
|---|---:|---:|
| Reader V3 score | 6.084% | 533,398 |
| Local Reader V3 mean | 6.024% | 527,633 |
| Two local ranks added | 5.743% | 505,648 |
| Argus V3 score | 5.634% | 498,946 |
| Local Argus V3 mean | 5.594% | 494,077 |

**The two-rank method failed the decision rule.** It reduced false blanks in 8/8 views but by only 5.60% on the equal-scroll measure, short of 10%. The simpler Argus neighborhood control did better (8.06% vs Reader, 39,321 fewer errors pooled). Most of that difference was already present without smoothing. This is an exploratory comparison, **not** evidence of a better trained reader. Argus is itself derived from Reader V3. The 0.25 sensitivity check has zero retained errors for both PHerc0306B views under every method.

![One high-disagreement tile per view, including introduced errors](results/blank-examples.png)

The examples deliberately show the tile with the most changes on reference ink per view, counting both directions equally. They are not representative. `results/blank-examples.json` includes crop-relative coordinates and full-view counts for Argus local vs Reader. `results/blank.csv` gives every ordering's error count; its fixes, introduced and swapped columns compare **two ranks** vs Reader. `results/blank.json` has input hashes, rates and paired 384px cell intervals (within views, not population estimates). `blank_protocol.json` records the protocol.

### Replay or try your own proposals

From the extracted `onesheet-blankcheck` directory with [uv](https://docs.astral.sh/uv/):

```bash
shasum -a 256 -c SHA256SUMS
uv run --frozen blank_score.py
uv run --frozen blank_panels.py
```

Example for PHerc1447 w060. Replace `proposed` with your existing boolean blank mask on the same pixel grid for your own data. A score is a uint16 ink probability times 65,535; zero is reserved for missing predictions. The centered 17×17 mean excludes padding and reads across tile boundaries. Never use zero-filled holes as evidence of a blank.

```python
import numpy as np
from blank_selection import keep_blanks

reader = np.load("data/duet/maps/w060-base.npy", mmap_mode="r")
argus = np.load("data/duet/argus/maps/w060-base.npy", mmap_mode="r")
ref = np.load("data/v3/test/w060-labels.npy", mmap_mode="r")
proposed = (ref != 0) & (reader < 32768)
keep = keep_blanks(proposed, argus)          # local Argus control
assert keep.sum() == 1425549 and (ref[keep] == 2).sum() == 188540
dual = keep_blanks(proposed, reader, argus)   # tested two-rank method
```

Labels are `0` ignored, `1` blank, `2` ink. `cases.json` in each label directory gives source URLs and crop origins in row/column order. `data/v3/test/` covers the Vesuvius Challenge PHerc0841 supervision/validation intersection projected onto the native grid and [Youssef Nader's PHerc1447](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317) certainty masks with labels above 127 marked ink. `data/consensus/fresh/` uses original reference tracings from [Vincent Lemonnier and contributors](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels/tree/e5db4e3708dcc9d2377953e48ec13173981775a6) on PHerc0306B and 0846B. Some tracings are model-assisted, some views overlap, and no optical truth is assumed.

Scores are single-pass, 17-layer, 384px Hann-blended predictions from [Domenico Russo's Reader V3](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) and [ruiconte's Argus V3](https://huggingface.co/ruiconte/argus-v3/tree/dc8eaad65adda3722a8c57d93fb5cb98811e845b), not whole-page renders. No reader weights included. Code MIT; derived maps, crops and references CC BY-NC 4.0. See LICENSE.

## Native per-scroll NPZ controls

Choose `onesheet-0500p2.zip` (66 cubes, 163,370 surface voxels, 2,037 optional negatives per arm) or `onesheet-0814.zip` (87 cubes, 266,968 surface voxels, 4,271 optional negatives per arm). **Same targets as [v0.7](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.7.0), not new labels.** Each contains its own `surface.npz`, volume URL in `source.json`, cube footprints in `cubes.csv`, the original 9B `split74.cube` loader and SHA-256 checksums. Use NumPy after extraction:

```python
import numpy as np
from split74 import cube

with np.load("surface.npz", allow_pickle=False) as arrays:
    d = dict(arrays)
for site in d["site"]:
    y = cube(d, site)  # local 128³ ZYX: -1 ignore, 0 blank, 1 ink
    # Separate experiments: cube(d, site, gap="ink") or gap="blank".
```

Both options add **negative** voxels. Match the crop order, augmentations and training budget. `points_zyx` is float32 global level zero; round to even before subtracting `origin_zyx` to get local `voxel_zyx`. `block` indexes `site`; `offsets` groups the surface points by `scribble_id`. `air_parent` indexes the reordered point rows, `air_voxel_zyx` contains local voxel coordinates and `air_gray` the CT values. Column 0 is near ink, 1 near blank at the same signed `air_step` along `normals_zyx`. The NPZ is **not** the Uniform/Soft draw or ranking trial. Tested against all three corresponding v0.7 STOS sets. No CT or weights included.

These are registered [Reader v2 pseudo-labels](https://huggingface.co/datasets/domenicor046/reader-v2-labels) plus optional low-density candidates, not hand annotations or proven air. Zero dilation. Exclude any cubes intersecting your full validation footprint. Derived data CC BY-NC 4.0; see LICENSE.

## Native 3D matched training

[Download one ZIP](https://github.com/praysimanjuntak/onesheet/releases/download/v0.6.0/onesheet-matched-3d.zip) · [Protocol fixed before model training](https://github.com/praysimanjuntak/onesheet/blob/895da9d4b4b5196ff1508556fd103f192fed8ab7/matched_protocol.json) · [Per-cube sampling](https://github.com/praysimanjuntak/onesheet/blob/v0.6.0/results/matched-support.csv) · [Comparison image](https://github.com/praysimanjuntak/onesheet/blob/v0.6.0/results/matched-comparison.png).

**Question:** if the input voxels and training schedule stay fixed, does changing the training class using the canvas registration help a 3D classifier? Neither arm uses a mesh, a partner prediction, a confidence score or a normal as model input. Geometry selects the query positions. This is a local classification test, not a whole-page reader or a 3D prize submission.

```bash
unzip onesheet-matched-3d.zip
cd onesheet-matched-3d
shasum -a 256 -c SHA256SUMS
uv run --frozen --python 3.13 matched_score.py
uv run --frozen --python 3.13 matched_panels.py
# Optional: refit both arms, replacing the supplied weights inside this folder.
uv run --frozen --python 3.13 --extra train matched_reader.py train
```

The kit includes the training and evaluation inputs. After installing the pinned dependencies, you can fit and score entirely offline. Use a separate copy for new experiments. To train your own model, load the arrays directly:

```python
import numpy as np

root = "data/matched/"
with np.load(root + "points.npz") as d:
    take = d["selected"]
    original = d["original"][take]
    registered = d["registered"][take]
ct = np.load(root + "train.npy", mmap_mode="r")
assert ct.shape == (82411, 9, 9, 9)
assert np.count_nonzero(original != registered) == 4916
```

`points.npz` contains the **full matched table**, in provenance order and increasing local `point_id`. For `site[j]` use `offsets[j]:offsets[j+1]`. `zyx` is the global float32 level-0 CT entry in native Z,Y,X order. `original` and `registered` are uint8 (0 blank, 1 ink); missing supervision in either arm is excluded. `train.npy` contains **only selected rows**, in order, with 9³ uint8 CT centered at the nearest-even global voxel. In the full table, two distinct blank anchors in `0814_26_16_19` round to one voxel. No selected training voxels collide within a scroll. **Do not randomly split patches:** nearby examples share CT.

| Object | 128³ cubes | Shared positions | Changed labels | Selected for training |
|---|---:|---:|---:|---:|
| PHerc0139 | 100 | 479,381 | 2,119 | 26,919 |
| PHerc0009B | 74 | 146,628 | 681 | 17,522 |
| PHerc0500P2 | 66 | 163,370 | 662 | 15,652 |
| PHerc0814 | 87 | 266,970 | 1,454 | 22,318 |

The [original labels](https://huggingface.co/datasets/domenicor046/reader-v2-labels/tree/112fe71eb71bcd382a793f61bb53ab4b18313b47) are pseudo-labels derived from team maps. Read the original mask at the nearest native row/column and again with the published integer [Thomas–Chicoineau](https://github.com/slchicoineau-creator/tifxyz-canvas-map) shift. Among 1,056,349 shared positions, 2,500 change from blank to ink and 2,416 from ink to blank. These are **disagreements**, not verified errors. The original anchor selection favored clean registered neighborhoods. This comparison is conditional on that selection and holds the CT entry position fixed.

All 4,916 changed labels are deliberately retained, along with at most 128 unchanged examples per class per cube. Changes are 5.97% of this training draw versus 0.47% of the full table. The same 82,411 native patches, initial weights, order and transforms are used within each seed; 38,414 vs 38,498 positive targets. Each fit uses three valid 3D convolutions, four epochs and plain binary cross-entropy. No test-driven tuning. A nine-voxel patch spans only about 0.08 mm, so there is little in-plane stroke context.

**Evaluation:** both endpoints of all 207,417 previously studied Duet pairs on PHerc0841 and PHerc1447. These are separately annotated, partially model-assisted references, not optical truth or 207,417 independent letters. Average the two seeds' logits first, then weight the objects equally for the primary AP. At 80% positive-endpoint recall per scroll, measure the blank-partner error and recovery of both inked endpoints. The paired intervals resample 256³ blocks within each object with the threshold refitted. They do not express uncertainty across scrolls or training seeds.

### Rebuild predictions

`matched_score.py` scores the stored logits. To evaluate the included weights or a new fit, expand the compact CT inputs first. The endpoints overlap: storing each voxel once per review cell takes 29,099,229 bytes instead of 302,413,986 bytes of patch data. `unpack` uses only the included coordinates and voxels, writes about 288 MiB and checks both reconstructed `.npy` files against `results/matched-hashes.json`. `predict` uses no reference labels.

```bash
uv run --frozen --python 3.13 matched_offline.py unpack
uv run --frozen --python 3.13 --extra train matched_reader.py predict
uv run --frozen --python 3.13 matched_score.py
uv run --frozen --python 3.13 matched_panels.py
```

`data/matched/{0841,1447}.npy` has shape `(pairs, 2, 9, 9, 9)` in Duet's original row and A/B order. To score a different reader, save an `(N, 2)` array of finite ink scores, higher meaning more likely ink, for each object. For example, `uv run --frozen duet_score.py 0841 --scores new-0841.npy`. Keep these objects out of training. Labels and coordinates come from the [Duet reference set](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.4.0).

To rebuild the matched training set from source, see [reproduction](https://github.com/praysimanjuntak/onesheet/tree/v0.6.0#reproduction). Code MIT, derived targets and CT crops CC BY-NC 4.0. This kit contains public Vesuvius Challenge CT subvolumes, not entire scans. See LICENSE for credits and terms.

### Original and registered 3D results

**The registered arm failed the predeclared test.** Equal-scroll average precision (AP) moved from 0.28151 to 0.28634, but PHerc1447 lost AP and lost 157 of 13,304 both-ink successes on net (−1.18 percentage points). The allowed loss was one point. The two individual runs also disagree: mean AP changed by −0.00988 for seed 42 and +0.00744 for seed 93. No larger run is recommended from this result.

| Test object | Training labels | AP ↑ | ROC AUC ↑ | Mixed pairs: blank marked ink ↓ | Both ink: both found ↑ |
|---|---|---:|---:|---:|---:|
| PHerc0841 | Original | 0.30193 | 0.51688 | 5,321 / 6,359 | 573 / 725 |
| PHerc0841 | Registered | 0.31456 | 0.53384 | 5,121 / 6,359 | 570 / 725 |
| PHerc1447 | Original | 0.26108 | 0.48687 | 61,087 / 77,021 | 8,588 / 13,304 |
| PHerc1447 | Registered | 0.25813 | 0.48404 | 61,167 / 77,021 | 8,431 / 13,304 |

These 8,045-parameter models are weak. AP is near the fraction of ink endpoints (0.30652 and 0.26615); at 80% recall, most blank partners are wrongly marked as ink. PHerc0841 improves by 200 blank decisions on net, but PHerc1447 adds 80 errors. The paired 95% block intervals for change in blank-partner error are [−6.09, −0.025] and [−0.79, +0.66] percentage points, respectively. Both-ink recovery changes are uncertain on both objects. This is not evidence of improved letter recovery.

[All seeds and strata](results/matched-transfer.csv) · [Paired intervals and decision](results/matched-transfer.json) · [Initialization and losses](results/matched-fit.json) · [Panel locations](results/matched-cells.json). The five views below were chosen by query density, not by gain. The first and fourth are entirely or nearly blank in the reference; note how much false ink remains. No predictions outside queried positions are shown.

![Five fixed evaluation cells, showing which errors were fixed and which were introduced](results/matched-comparison.png)

## Matched STOS targets

[Target-only ZIP](https://github.com/praysimanjuntak/onesheet/releases/download/v0.6.0/onesheet-matched-stos.zip) · [SHA-256](https://github.com/praysimanjuntak/onesheet/releases/download/v0.6.0/onesheet-matched-stos.zip.sha256) · [Full CT kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.6.0/onesheet-matched-3d.zip).

For a larger 3D model, compare `data/matched/stos/original.json` and `registered.json` in **separate** runs. Keep the neighboring Parquet files in the same directory. Both arms have exactly 82,411 positions over 327 training cubes at level zero (PHerc0139, 0009B, 0500P2, 0814). `cubes.csv` has scan IDs, half-open ZYX bounds, target counts and CT hashes. It includes the 74-cube 9B split. Check your own validation footprint against the full training input, not just the center voxel.

Use the same cube order, augmentations, weights and steps. Use `--tube-radius 0` in STOS, or `dilate_radius=0` and `include_grown=False` in Flywheel. The coordinates are global Z,Y,X; round to nearest even before subtracting the origin. Every unlisted voxel is ignored. Do not sample by positive count or by scribble ID: group membership changes with the label, and one original cube has no positive points. [Flywheel replay](https://github.com/praysimanjuntak/onesheet/blob/v0.6.0/results/matched-consumer.json) checks all 327 cubes per arm against the exact point selection. This verifies loading, not training performance.

[Reader v2](https://huggingface.co/datasets/domenicor046/reader-v2-labels/tree/112fe71eb71bcd382a793f61bb53ab4b18313b47) pseudo-labels, not hand annotations. 4,916 training classes differ (38,414 original positives, 38,498 registered). All disagreements were kept on purpose: a stress test on the existing selected positions, **not** an estimate of uncorrected error rates. This is not the v0.5 Soft training pack and does not certify eligibility for another prize. See LICENSE for source credit and CC BY-NC 4.0 terms.

## CT-checked gap training

[CPU training and score replay](https://github.com/praysimanjuntak/onesheet/releases/download/v0.7.0/onesheet-gaps.zip) · [SHA-256](https://github.com/praysimanjuntak/onesheet/releases/download/v0.7.0/onesheet-gaps.zip.sha256) · [Four STOS sets](https://github.com/praysimanjuntak/onesheet/releases/download/v0.7.0/onesheet-gap-stos.zip) · [Design locked before fitting](https://github.com/praysimanjuntak/onesheet/blob/7caa53db042442d243428159328708737f8d657a/gap_protocol.json).

A fixed offset from a marked stroke can land in a dark gap, inside papyrus or near another marked surface. To test which negatives help, keep all original targets and compare three ways of choosing extra negatives against adding none. This is a new comparison on four training objects, not a replication of another reader or a claim about legible text.

| Object | Training cubes | Surface points | Extra negatives per treatment | Blind offsets rejected by the screen |
|---|---:|---:|---:|---:|
| PHerc0139 | 100 | 479,381 | 13,721 | 5,688 |
| PHerc0009B | 74 | 146,628 | 1,346 | 536 |
| PHerc0500P2 | 66 | 163,370 | 2,037 | 944 |
| PHerc0814 | 87 | 266,968 | 4,271 | 1,816 |

The base uses **all common-support rows** of v0.6, not just the small 9³ training sample. Two blank records in `0814_26_16_19` mapped to one voxel; both were removed. All arms share 1,056,347 unique supervised voxels and the six extra 9B exclusions. These are registered Reader v2 pseudo-labels, not additional hand annotations. [Per-cube sources and counts](results/gap-support.csv).

We tested signed offsets ±3 to ±6 along each oriented normal. A checked candidate must have native gray 1–60, all six axial neighbors 1–80, and be at least 2.5 voxels from all published anchors in the cube, including those not retained for training. We reject mixed-parent collisions and keep at most one checked location per parent and voxel. Pair near-blank and near-ink candidates by **32³ cell**, exact signed step and eight-level gray bin. Match a third offset from an ink parent in the same cell at the same step, sampled without reading CT. Even that blind control cannot overwrite a known anchor. All extras are negative, even in the near-ink arm.

This yields **21,375 matched triples in 1,997 cells of 296 cubes**. Of the blind offsets, 8,984 (42.0%) fail the density or clearance screen; 3,426 have center values above 80. These are filter decisions, **not** an error rate or proof that the rejected locations carry ink. Blind and near-ink sets share 4,318 voxels. The other 31 cubes still supply surface supervision. PHerc0139 supplies 64% of all triples. The comparison is conditional on cells with both types of parent, not all scrolls or arbitrary offsets.

![One matched training triple per object, showing the raw CT around the parent and proposed negative](results/gap-examples.png)

### Screen existing offset negatives

`gap_sampling.py` only needs NumPy and SciPy. Pass a native uint8 CT block and coordinates **local to that block** in Z,Y,X order. Supply all known surface positions as floating-point anchors, not just positives. The result preserves candidate order. Independently exclude padding, holdouts and conflicts; leave rejected locations unsupervised. This does not identify true blank papyrus or undo labels a checkpoint has already learned.

```python
from gap_sampling import gap_mask

keep = gap_mask(ct, candidate_voxels, surface_points)
accepted = candidate_voxels[keep]
```

### Four-arm 3D transfer test

One raw-CT [3D U-Net](https://github.com/praysimanjuntak/onesheet/blob/v0.7.0/reader.py) per seed (42, 93, 117), 1,200 pretraining updates each, then four separate 500-update fine-tunes per seed. The controls start from the exact same weights and see the same 48³ crops, 32³ supervision cells and flips. Each matched treatment adds the same number of negatives in each cell. The baseline adds none. Actual counts, weights, and hashes of crop and augmentation schedules are in [the training record](results/gap-fit.json).

Score every endpoint of all 207,417 Duet pairs on PHerc0841 and PHerc1447. Neither object was used to train these models. The references are previously examined and partially model-assisted, not blind optical truth. No normal search or mate input. Average logits across seeds before scoring, then weight the two objects equally. Refit the 80% recall threshold separately for each object and method, keeping ties. Blank-partner error asks how often the blank side of a mixed pair is marked ink. Both-ink recovery requires **both** sides to survive. Neither measure proves physical sheet adjacency.

**The near-ink treatment failed the predeclared rule.** Equal-scroll average precision (AP) rose from 0.28316 without extras to 0.29519 near ink, but blind offsets reached 0.29452. Near ink beat none by +0.01916, +0.00787 and +0.00033 AP in the three individual seeds. Averaging hides the reversal below.

| Test object | Extra negatives | AP ↑ | ROC AUC ↑ | Blank partner called ink ↓ | Both sides found ↑ |
|---|---|---:|---:|---:|---:|
| PHerc0841 | None | 0.29426 | 0.46265 | 5,666 / 6,359 | 543 / 725 |
| PHerc0841 | Blind | 0.33577 | 0.54253 | 5,368 / 6,359 | 539 / 725 |
| PHerc0841 | Near blank | 0.32788 | 0.53469 | 5,379 / 6,359 | 556 / 725 |
| PHerc0841 | Near ink | 0.33990 | 0.54938 | 5,314 / 6,359 | 531 / 725 |
| PHerc1447 | None | 0.27205 | 0.49853 | 58,727 / 77,021 | 9,022 / 13,304 |
| PHerc1447 | Blind | 0.25328 | 0.47665 | 61,549 / 77,021 | 8,824 / 13,304 |
| PHerc1447 | Near blank | 0.25695 | 0.48115 | 61,512 / 77,021 | 8,922 / 13,304 |
| PHerc1447 | Near ink | 0.25048 | 0.47302 | 61,942 / 77,021 | 8,800 / 13,304 |

Near ink reduced blank-partner errors by 352 on PHerc0841 but added 3,215 on PHerc1447 compared with no extras. Recovery of both inked sides fell by 1.66 and 1.67 percentage points, respectively, above the one-point loss limit. The paired 95% intervals for these changes all include zero. These small readers often labeled blank papyrus as ink. **Do not treat the screen as a proven model improvement.** Test on additional objects with independent annotations and retain both-ink cases.

[Individual seeds and strata](results/gap-transfer.csv) · [Paired block intervals and decision](results/gap-transfer.json) · [Five display cells](results/gap-cells.json). The intervals resample 256³ regions within an object, not reader initializations or scrolls. These are the same five coverage-selected views as v0.6, not the best five. The rightmost column compares near ink against no extra negatives.

![Five fixed transfer views with all treatments and changed decisions](results/gap-comparison.png)

### Reproduce a run

The [v0.7 code and data kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.7.0/onesheet-gaps.zip) includes the labels, public block addresses and hashes, the three initial fits, all twelve final models, predictions, reference pairs and analysis. No raw CT is required to reproduce the scores and transfer figure. Run in a fresh directory with [uv](https://docs.astral.sh/uv/); the environment needs internet on first install.

```bash
unzip onesheet-gaps.zip
cd onesheet-gaps
shasum -a 256 -c SHA256SUMS
uv run --frozen --python 3.13 gap_score.py
uv run --frozen --python 3.13 gap_panels.py compare
```

For new prediction or training, the following fetch only the necessary public level-0 blocks. Acquisition reuses complete files and checks every SHA-256. Run in a **separate copy**: training replaces the weights, prediction replaces the stored logits. Fetching the two test objects transfers 594 MiB. Training needs another 654 MiB.

```bash
# Optional: train all seeds from scratch. Skip these two lines for the included weights.
uv run --frozen --python 3.13 gap_data.py train
uv run --frozen --python 3.13 --extra train gap_reader.py train

# Rebuild all 414,834 endpoint predictions.
uv run --frozen --python 3.13 gap_data.py 0841
uv run --frozen --python 3.13 gap_data.py 1447
uv run --frozen --python 3.13 --extra train gap_reader.py predict
uv run --frozen --python 3.13 gap_score.py
uv run --frozen --python 3.13 gap_panels.py compare
```

`gap_panels.py examples` uses the training CT only. `gap_stos.py` generates the four complete Parquet sets without any CT. To rebuild the candidate table itself, use the [source instructions](https://github.com/praysimanjuntak/onesheet/tree/v0.7.0#reproduction).

### Using the training arrays

`data/gap/targets.npz` is in the order of `results/gap-support.csv`, which includes the exact volume ID, half-open ZYX bounds and CT block digest for each site. For site `j`, slice the surface rows with `offsets[j]:offsets[j+1]` and the additional negatives with `extra_offsets[j]:extra_offsets[j+1]`. A surface row contains a global float32 `points_zyx`, a unit `normals_zyx` toward denser material, the original within-cube `point_id`, a segment index into the site's provenance and an `ink` class. `voxel_zyx` and `extra_voxel_zyx` are local uint8 indices, rounded globally to nearest even before subtracting the cube origin. `extra_parent` points to rows in this flattened table, not original point IDs. Each triple records three gray values and one signed offset in native voxels.

```python
import numpy as np

with np.load("data/gap/targets.npz") as f:
    data = dict(f)

def targets(j, arm):
    base = slice(*data["offsets"][j:j+2])
    extra = slice(*data["extra_offsets"][j:j+2])
    y = np.full((128, 128, 128), -1, dtype=np.int8)
    y[tuple(data["voxel_zyx"][base].T)] = data["ink"][base]
    if arm != "none":
        column = {"blind": 0, "blank": 1, "ink": 2}[arm]
        y[tuple(data["extra_voxel_zyx"][extra, column].T)] = 0
    return y  # -1 ignore, 0 negative, 1 positive
```

Use one arm at a time. **Even the `ink` column adds negatives**, not positives. The name describes the parent label. Keep both scrolls used for scoring out of training and do not split nearby points randomly.

## Four matched STOS arms

[Download all four complete target sets](https://github.com/praysimanjuntak/onesheet/releases/download/v0.7.0/onesheet-gap-stos.zip) · [SHA-256](https://github.com/praysimanjuntak/onesheet/releases/download/v0.7.0/onesheet-gap-stos.zip.sha256) · [Control design and results](https://github.com/praysimanjuntak/onesheet/tree/v0.7.0#ct-checked-gap-training).

Use **one** manifest in `data/gap/stos/` per run with its neighboring Parquet file. All four include the same 1,056,347 surface voxels (202,038 ink). No arm changes the class or position of an existing target. The last three each add exactly 21,375 negative voxels. These are experiments, not a recommendation to overwrite training labels.

| Manifest | Additional negative | Total supervised voxels |
|---|---|---:|
| `none.json` | None | 1,056,347 |
| `blind.json` | Ink-parent offset chosen without consulting CT | 1,077,722 |
| `blank.json` | Low-density offset near a blank target | 1,077,722 |
| `ink.json` | Low-density offset near an ink target | 1,077,722 |

Level 0, global ZYX. Surface points are float32, extra points are exact voxel centers. Round to nearest even globally before subtracting a crop origin. The Parquet class of the extra rows is `no_ink`, with `source` set to `blind-offset` or `ct-gap-candidate` and `grown=false`. It does **not** mark a second sheet as blank. Other voxels are ignored. Set `--tube-radius 0` for STOS or `dilate_radius=0`, `include_grown=False` in Flywheel. Changing the negative group count can change a scribble-based sampler: keep crops, augmentations and optimization identical for matched trials. Use the [full kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.7.0/onesheet-gaps.zip) for the precise cell sampler and per-point parent IDs.

`results/gap-support.csv` records every volume, 128³ training cube, half-open bounds, counts and raw CT hash. [Unmodified Flywheel](https://github.com/praysimanjuntak/onesheet/blob/v0.7.0/results/gap-consumer.json) reproduced all 1,308 arm/cube combinations with its spatial checks enabled. That checks loading, not eligibility for another prize or an improvement in ink detection. Apply your own full validation-footprint exclusion to all arms before training.

Based on Vesuvius Challenge CT and Domenico Russo's [Reader v2 labels](https://huggingface.co/datasets/domenicor046/reader-v2-labels/tree/112fe71eb71bcd382a793f61bb53ab4b18313b47) with the Thomas–Chicoineau registration. Pseudo-labels, not new manual annotations. See LICENSE for attribution and CC BY-NC 4.0 terms.

## Native STOS for 8–9 µm CT

[Download](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/onesheet-native-stos.zip). Inside `data/depth/targets/`, `soft.parquet` holds 950,153 positions (164,616 ink) in 333 fixed 128³ training cubes on PHerc0139, 0009B, 0500P2 and 0814. Same IDs, labels and native level-zero float32 ZYX as [v0.4 Soft](https://github.com/praysimanjuntak/onesheet/releases/download/v0.4.0/onesheet-soft.zip). Use `soft.json` as the [Villa STOS manifest](https://github.com/ScrollPrize/villa/tree/c7de81c8636873ab51e2d16b2b1bedc640914077/vesuvius/src/vesuvius/ink_detection/stos). **Pass `--tube-radius 0`**: the rows contain independent points, never connect or expand them. For exact matched budgets also pass `--papyrus-threshold 0` so CT filtering cannot change the support.

`source=reader-v2-pseudo` means registered [Reader v2 training labels](https://huggingface.co/datasets/domenicor046/reader-v2-labels/tree/112fe71eb71bcd382a793f61bb53ab4b18313b47), made from team ink predictions. `grown=false` makes the Villa seed default explicit: these were not generated by STOS `grow`. **Not human scribbles.** The [Flywheel rasterizer](https://github.com/VividhDesign/vesuvius-flywheel/blob/2f29a5aef5c02f7e8a62461e997ad97f1f950d03/src/vesuvius_flywheel/ink3d/parquet_targets.py#L100-L141) requires this column. We checked every voxel, class and count in each of the 333 cubes with its original spatial firewall, no dilation and no grown points. [Local loader check](https://github.com/praysimanjuntak/onesheet/blob/v0.5.0/results/depth-consumer.json), not independent adoption or clearance of upstream teachers for any contest.

`cubes.csv` gives the native half-open ZYX boxes, volume IDs, CT chunk hashes, `sampled` (Soft) and `matched` (experimental) counts. Keep the **whole input footprint** inside an allowed box, and remove validation objects before training. Do not recenter a cube on a point and assume the same clearance. PHerc0009B excludes `20250919130642` including a 32-voxel margin around valid quad bounds. Unlabeled voxels must be ignored, not used as blanks.

One Flywheel check from the unzipped archive root, in an environment with the pinned Flywheel source on `PYTHONPATH`:

```python
from vesuvius_flywheel.compliance.firewall import ComplianceFirewall
from vesuvius_flywheel.ink3d.parquet_targets import StosParquetIndex

index = StosParquetIndex("data/depth/targets/soft.parquet", firewall=ComplianceFirewall())
out = index.rasterize_bbox(scroll="PHerc0009B", volume_id="20250521125136",
    bbox_zyx=(4736, 4096, 3584, 4864, 4224, 3712), pyramid_level=0,
    include_grown=False, dilate_radius=0, purpose="train")
assert (out["n_pos_pts"], out["n_neg_pts"]) == (310, 416)
```

## Training on signed CT profiles

[Download the profiles](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/onesheet-rays.zip). One file for training (1,131,217 positions in 333 blocks), another for testing (225,272 in 72 blocks). A gap of at least one 128-voxel z layer separates the splits within each object. These are correlated pseudo-labels from the same teacher. Keep the test blocks out of training, calibration and model selection.

```python
# From the unzipped onesheet-rays directory. No network or GPU needed.
import numpy as np

with np.load("data/depth/profiles/train.npz") as d:
    take = d["sampled"]                         # original Soft draw
    x = d["rays"][take].astype("float32") / 256
    y = d["ink"][take]                          # 0 blank, 1 ink
    assert x.shape == (950153, 25) and y.sum() == 164616
```

Each row samples a trilinear line along the native unit normal at **−6 to +6 voxels, step 0.5**, encoded as uint16 in units of 1/256 gray level. Index 12 is the original CT entry; increasing indices point toward denser material on average, not a guaranteed recto sign. `12 + mesh_delta2` indexes the original mesh position. The half-step samples are interpolated, not a new higher-resolution scan.

`offsets[j]:offsets[j+1]` selects `site[j]` in point-ID order. `segment` indexes that site's segment list in `sites.json`. `pairs` indexes the flattened rows, not within-site IDs. Per-site `delta2` is the training-calibrated displacement in half voxels. Training-only `quarters` (0–4) is a weight, not a probability; zero means no reliable match to the registered label. `sampled` identifies the v0.4 draw, `matched` the subset for the paired trial. Do not apply weights twice.

To train both CPU models with [uv](https://docs.astral.sh/uv/), use the included scripts. No Git checkout, CT download or pretrained weights required. The first `uv run` installs the locked dependencies.

```bash
unzip onesheet-rays.zip
cd onesheet-rays
shasum -a 256 -c SHA256SUMS
uv run --frozen depth_score.py
```

Fits use only seven signed CT samples and their quadratic products, with the same 109,316 training indices in each fit. No spatial context or pretrained model. This is a small baseline for label experiments, not a competitive full reader.

## Matched depth trial

[Experimental pack](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/onesheet-depth.zip) · [Fixed protocol](https://github.com/praysimanjuntak/onesheet/blob/28788816679d2317dd4003f75b06e69cfcc9797a/depth_protocol.json). Inspired by [Jonathan8520's depth-selection experiments](https://github.com/Jonathan8520/vesuvius-3d-ink-labels/blob/main/docs/report.md). Instead of moving positives toward local bright spots, move both classes together by one offset chosen from **other** training z layers. The offset maximizes mean signed ink-minus-blank CT contrast with a small displacement penalty, balancing segments and sites within each object. On test blocks use only training-site calibration.

Run `data/depth/targets/entry.json` versus `depth.json` on identical 128³ boxes from `cubes.csv`. Use separate runs, fixed seeds, crops and training budgets, `--tube-radius 0 --papyrus-threshold 0` and no dilation. This is **not** the separate v0.4 Uniform versus Soft 9B trial. Both arms contain the same 949,756 points (164,464 ink). We removed 397 positions from **both** arms to prevent nearest-even voxel collisions in either. Out of 664,751 displaced positions, 529,538 change rounded voxel. `alignment.parquet` shares `scribble_id` and list boundaries with both arms: `point_id` within the original site, confidence `quarters`, and the unit `normals_zyx`. Compute offsets before adding the block origin to avoid rounding drift.

**Negative primary result.** Across 71 qualifying held-out blocks (124,621 positions), mean within-segment intensity AUC was 0.5283 at entry and 0.5333 after calibration (paired 95% block interval for change −0.0137 to +0.0245). The unrefined mesh scored 0.5633. Intensity is a proxy, not a measured ink location. One block had no segment with at least 16 of each class; the reader test used all 72.

With the fitted profile readers, blank partners incorrectly marked ink fell from 292 to 265 of 406 at 80.05% mixed-positive recall, but both-positive recovery fell from 5/11 to 4/11. Mean block AUC fell from 0.5502 to 0.5476. On **15,679,236 reference pixels in eight views** with a common fixed center, mean AP rose from 0.2714 to 0.2735 but fell on 0306B and 0841; AUC fell from 0.5298 to 0.5277. These are means within scrolls then across scrolls. The older 9B Soft-versus-Uniform profile advantage also did not transfer (0.5292 vs 0.5299 AUC).

[CT examples](https://github.com/praysimanjuntak/onesheet/blob/v0.5.0/results/depth.png) · [Block results](https://github.com/praysimanjuntak/onesheet/blob/v0.5.0/results/depth-score.json) · [Eight views](https://github.com/praysimanjuntak/onesheet/blob/v0.5.0/results/depth-transfer.csv) · [Fitted coefficients](https://github.com/praysimanjuntak/onesheet/blob/v0.5.0/results/depth-models.json)

## Paired native evaluation profiles

[Download the standalone Duet profile kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/onesheet-rays-duet.zip). **Evaluation only.** 207,417 nearby pairs (414,834 locations), each side with its own reference annotation on PHerc0841 or PHerc1447. Same locations and references as v0.4 Duet, not new manual labels or proof of physical adjacency. The kit includes both frozen training fits, CPU scoring code and the native CT signals.

```bash
unzip onesheet-rays-duet.zip
cd onesheet-rays-duet
shasum -a 256 -c SHA256SUMS
uv run --frozen depth_duet.py
```

`data/depth/external/<scroll>.npz` contains `rays`, shape `(pairs, 2, 37)`, uint16 divided by 256, **−9 through +9 native voxels at half steps from the published mesh**. Index 18 is the mesh. Unlike the training profiles, these preserve the raw signed query normals. The middle dimension follows the A/B columns of `data/duet/pack/<scroll>.parquet` and the matching `-queries.npz` file. Train on neither the scores nor the references. To evaluate your own `(pairs, 2)` predictions in the same order, run `uv run --frozen duet_score.py 1447 --scores my_scores.npy`.

The [secondary protocol](https://github.com/praysimanjuntak/onesheet/blob/90c2cb3213b962f5675a4432c441117b3c5d13f9/depth_duet_protocol.json) was set **after** the rendered transfer test. Orient the ray by the mean CT contrast of its segment, locate material entry and keep every point. Cross the two fits with both sampling centers, using the same training-only pooled displacement (+0.5 voxel) on both objects. This is not a mesh-free comparison or a new blind test. [Per-stratum scores](https://github.com/praysimanjuntak/onesheet/blob/v0.5.0/results/depth-duet.csv) · [Paired block intervals](https://github.com/praysimanjuntak/onesheet/blob/v0.5.0/results/depth-duet.json).

**The native-pair comparison failed on both objects.** At 80% endpoint recall with every pair included, the depth fit at its shifted center versus the entry fit at entry reduced PHerc0841 blank-neighbor error (83.30% → 73.31%) but also reduced both-ink recovery (58.34% → 53.10%). PHerc1447 moved in the opposite direction: blank-neighbor error 79.26% → 80.63%, both-ink recovery 65.59% → 67.35%. All four paired 95% intervals included zero. These weak single-ray baselines show why fewer blank errors alone do not establish a better target.

## Depth examples

![Identical native CT sections showing original and displaced training targets and held-out intensity AUC](results/depth.png)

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

**Random STOS crops can reach that mesh.** The 32-voxel exclusion is for fixed blocks. Rotation, zoom and random anchor offsets can move a 128³ input outside its block. For the published 9B manifests, run `uv run --frozen run.py guard9b.py` in the OneSheet checkout. Put the resulting `data/depth/guard9b/` directory on `PYTHONPATH` for all training workers. In [STOS data.py](https://github.com/ScrollPrize/villa/blob/c7de81c8636873ab51e2d16b2b1bedc640914077/vesuvius/src/vesuvius/ink_detection/stos/data.py#L1714), import `reserved_9b` from `guard9b`. Insert this immediately after `bbox, theta_34 = crop_bbox_and_theta(...)`, before reading or staging the crop:

```python
if reserved_9b(self.specs[scroll_idx], bbox):
    continue
```

This rejects proposals whose half-open ZYX input box intersects any protected quad box plus the margin. It can reject rotated views that would miss the mesh. It does not delete labels, protect other validation cases, or affect fixed-cube training. Keep the manifest name `PHerc0009B`, the scan ID `20250521125136` in the volume path, and resolution `0`. Other named scrolls pass through. For validation on cubes, check their full extents separately.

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

To rebuild with the public source checkout: unpack the original `onesheet-data.zip` under `data/` and `onesheet-9b.zip` in the checkout, then run `uv run --frozen run.py normals.py --trial onesheet-9b`. The builder checks both source digests and joins exact float32 positions inside each original site, segment and class. The kit has its own checksum because it was added after v0.4.0. [Source and trial protocol](https://github.com/praysimanjuntak/onesheet#pherc0009b-matched-trial). Derived labels and geometry CC BY-NC 4.0; see LICENSE.

## 9B fixed 74-cube trial

[Download the NumPy kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/onesheet-9b-74.zip) · [SHA-256](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/onesheet-9b-74.zip.sha256). For PHerc0009B at 8.64 µm, volume `20250521125136`, level zero. A reproducible subset of v0.4, not additional annotations or a trained checkpoint. The original 80 training cubes exclude the mesh `20250919130642` plus a 32-voxel margin. Six more training cubes were removed for a particular validation-cube split: `0009B_27_35_52`, `0009B_30_33_19`, `0009B_31_36_36`, `0009B_33_36_28`, `0009B_34_36_29`, `0009B_37_32_28`. No validation data are included. **Apply your own footprint checks.**

Run `uv run --no-project --with numpy split74.py` in the extracted folder to verify the files. Use exactly one set of training targets. `uniform.npz` and `soft.npz` have the same per-cube, segment and class counts: **19,177 ink and 112,348 blank positions each**. These are registered Reader v2 pseudo-labels, not manual labels or confirmation that a teacher meets separate contest requirements. Every other voxel is ignored.

```python
from split74 import load, cube

data = load("uniform")
site = data["site"][0]
target = cube(data, site)  # 128³ local ZYX: -1 ignore, 0 blank, 1 ink
origin_zyx = tuple(128 * int(v) for v in site.split("_")[1:])
```

**Optional gap experiment, Uniform only.** Compare `cube(data, site, gap="ink")` versus `cube(data, site, gap="blank")` in separate runs. Both add exactly 9,869 low-density negative voxels across 73 of the 74 cubes, near ink vs near blank, matched by cube, signed offset and CT intensity bin. Retain the no-gap baseline. These are **candidate air gaps, not blank labels on other sheets**. No improvement is claimed. Use the same starting checkpoint, batches, seed, training steps and spatial augmentations. No tube expansion or intensity-based dropping of gap targets. Check placement and both-ink retention at fixed recall, not just surface AUC.

Arrays: `site[block]` identifies each point's cube. `voxel_zyx` is local to `origin_zyx`; `points_zyx` is global float32 and `normals_zyx` is oriented toward denser material. `point_id` indexes the original site. All Uniform-only `air_parent`, `rank` and `both` indexes have been remapped to this **74-cube** file. Do not reuse row numbers from the 80-cube version. `air_voxel_zyx` is local. The 215 ranking triples span just seven cubes. A CPU profile pilot did not favor nearby over permuted partners; do not combine ranking with the gap test.

To reproduce, use the [original normals](https://github.com/praysimanjuntak/onesheet/releases/download/v0.4.0/onesheet-9b-normals.zip) and [off-sheet controls](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/onesheet-9b-contrast.zip). From the extracted 74-cube kit run `uv run --no-project --with numpy split74.py --rebuild ../onesheet-9b-normals.zip ../onesheet-9b-contrast.zip --folder rebuilt`. The script checks both input digests. See [OneSheet](https://github.com/praysimanjuntak/onesheet) and the included LICENSE for source attribution, terms and limitations.

## 9B off-sheet controls

[Separate download](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/onesheet-9b-contrast.zip) · [SHA-256](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/onesheet-9b-contrast.zip.sha256). This is an experimental supplement, **not a replacement for either v0.4 arm**. `contrast.npz` includes the exact 136,221 Uniform points, normals, classes and IDs. It is based on all 80 published training cubes. Apply your own full validation-cube exclusion to every arm first, not just the `20250919130642` segment exclusion. All controls stay in their original cube. Never add the two experiments together.

**Why not just mark both sides blank?** On the original Uniform arm, `p ± 16*n` for each ink point gives 43,214 proposed negatives. 920 leave their own cube. Among proposals inside their own cube, 61 round exactly onto labels of a different segment, including 19 existing ink targets. See `contrast-offsets.csv` for all offsets. Unknown locations remain unknown.

**A. Other-surface ranking.** 215 matched triples in just seven cubes. Each `rank` row indexes the flattened Uniform arrays: `[ink, nearby labeled blank, permuted labeled blank]`. The nearby point is on a different segment, 8–16 voxels away and within 2.5 voxels of both normal lines. Both labels have ≥3 confidence quarters and the intervening CT gap passed ≥7 of 9 parallel transects (`votes`). This does not prove consecutive sheets. `both` contains 37 candidate pairs labeled ink on both surfaces, never negative examples. Permutation preserves **exactly** the negative voxels, counts, cube and partner segment while moving each partner at least eight voxels. No extra voxel labels are needed.

For example, take column 1 (near) or 2 (permuted) in **separate** runs. On a native cube of logits add `0.10 * mean(softplus(logit[blank] - logit[ink]))` if a cube contains pairs, leaving the original loss and sampling schedule fixed. Apply identical spatial transforms to the targets and CT. The CPU pilot did **not** favor near over permuted: 0.58272 vs 0.58342 mean AUC on 17 held-out 9B blocks, paired interval on the difference −0.00331 to +0.00254. Both made 84/93 blank-partner errors at matched recall vs 67/93 without ranking. This is too sparse to recommend for a long run.

**B. Negative voxels in low-density gaps.** A separate test of whether weakly supervised air helps. Add column 0 of `air_voxel_zyx` (near ink) **or** column 1 (near blank) to the original Uniform blank set. 10,881 extra voxels per arm in 79 cubes. Pairs are matched by cube, signed offset (±3 through ±6 native voxels) and 8-level CT intensity bin. Candidate intensity ≤60/255, six axial neighbors ≤80, at least 2.5 voxels from every published site anchor, no voxel collisions. `air_parent`, `air_step` and `air_gray` give the source indices, signed offsets and measured intensities. These are candidate gaps, **not** blank papyrus, and no improvement has been established.

```python
import numpy as np

with np.load("contrast.npz") as f:
    d = dict(f)

def for_cube(site):  # call only after applying your holdout veto
    j = np.flatnonzero(d["site"] == site).item()
    here = d["block"] == j
    vox = d["voxel_zyx"]   # local Z,Y,X, not global coordinates
    target = np.full((128, 128, 128), -1, "i1")  # ignore
    target[tuple(vox[here].T)] = d["ink"][here]
    rank = d["rank"][here[d["rank"][:, 0]]]
    air = d["air_voxel_zyx"][here[d["air_parent"][:, 0]]]
    return target, vox[rank], air  # (128,128,128), (R,3,3), (A,2,3)
```

To reproduce the data and measured results, use a fresh [v0.5.0 checkout](https://github.com/praysimanjuntak/onesheet/tree/v0.5.0). Copy the three Python files from this add-on's `source/` into its root, replacing `profile_probe.py` in that disposable checkout. Unzip v0.4 `onesheet-data.zip` under `data/`, then `onesheet-9b.zip` and v0.5 `onesheet-rays.zip` at the checkout root. Run `uv run --frozen contrast.py build --trial onesheet-9b --profiles onesheet-rays/data/depth/profiles` (80 verified public CT chunks); then `uv run --frozen contrast.py pilot --profiles onesheet-rays/data/depth/profiles`. The add-on has its own SHA-256; the four original v0.5 archives are unchanged.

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
uv run --frozen run.py profile_probe.py --trial onesheet-9b
uv run --frozen run.py profile_probe.py --trial onesheet-9b --redraws data/duet/soft/points.parquet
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

[Protocol](https://github.com/praysimanjuntak/onesheet/blob/main/src/readers/duet_protocol.json) · [384 results](results/duet.csv) · [paired intervals](results/duet-bootstrap.json) · [blinded sections](results/duet-review.png) · [visual calls](https://github.com/praysimanjuntak/onesheet/blob/main/src/readers/duet_review.json) · [key](results/duet-review.csv) · [example coordinates](results/duet-examples.json).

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

The table below is the [v0.4 archive set](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.4.0). The [v0.5 downloads](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.5.0) are incremental, with their own hashes. Each new zip extracts under its own name. Do not mix SHA256SUMS files.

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

An experimental [context ranker](results/selector.json) learned from five PHerc0139 windings only. Two regularized logistic models rank positive and negative label reliability from local occupancy over six scales, without CT or V3 scores. On the three additional objects, with identical per-class counts, it gave 51,459 errors versus 53,929 for the interior rule but **lost on PHerc0814**. It also selected more false positives on all three. It failed the [predefined all-object test](https://github.com/praysimanjuntak/onesheet/blob/main/src/readers/selection_protocol.json).

A [separate negative-only check](https://github.com/praysimanjuntak/onesheet/blob/main/src/readers/background_protocol.json) used five eligible PHerc1667 windings, with 4× downsampling of the 2.399 µm teacher and human labels in the same frame, not a native rescan. w013 had no published validation array. At 2,391,929 selected negatives, the ranker mislabeled 94,872 ink pixels as blank versus 90,549 for the interior rule. It lost on four of five windings. [All outcomes](results/background.json) · [examples](results/background.png). Neither learned selection experiment altered the release masks.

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

Candidate pairs are mutual nearest matches across two segments with consistent normals, 8–36 voxels apart, and a central CT profile with material and a gap. A match can skip a wrap. In [100 initial cross sections](https://github.com/praysimanjuntak/onesheet/blob/main/src/labels/review.json), wide matches were especially ambiguous. The secondary `stable` filter requires separation ≤16 voxels and material–gap–material evidence on at least seven of nine parallel rays within five voxels. It keeps 6,505 training and 1,102 test pairs. It favors well-separated surfaces; do not use rejection as evidence that a region lacks ink.

**Blinded appearance check:** in 106 additional randomized examples from 87 previously unreviewed blocks, 48/53 passing vs 27/53 other matches had visibly separated bands at the markers. One AI visual reader, no labels or pass/fail displayed, equal group counts within object; distances are visible in the images. Some blocks contributed to both groups. Not human adjudication or a physical truth set. [Selections](https://github.com/praysimanjuntak/onesheet/blob/main/src/labels/blind_review.json) · [key](results/blind.csv) · [panels 1](results/blind0.png), [2](results/blind1.png), [3](results/blind2.png), [4](results/blind3.png).

## Evidence 3: controlled 3D reader trial — negative on the main endpoint

[Fixed protocol](https://github.com/praysimanjuntak/onesheet/blob/main/src/labels/protocol.json) · [all scores including individual seeds](results/heldout.csv) · [block uncertainty](results/bootstrap.json) · [transfer scores](results/transfer.csv)

A 229,649-parameter 3D U-Net reads only raw 128³ CT, not meshes. All arms used the same registered 2D targets and selected anchors, 1,800 AdamW updates per seed, seeds 42 and 93, two blocks per update, class-balanced samples, flips and XY transpose. `band` trains at the original mesh with ±1 normal samples. `surface` centers the same band at the CT entry. `paired` also replaces 128 of 512 randomly matched positive/negative pairs with opposite-class neighbors if the block has at least four at distance ≤22 voxels. All use the same BCE and pair ranking loss. The later nine-ray flag was **not** used to choose training points. No checkpoint selection on the test set. Ensemble results average logits.

| Model | Negative member above threshold at 80% positive recall | Positive ranked above neighbor | AP on all test anchors |
|---|---:|---:|---:|
| Original band | 289/406 (71.2%) | .660 | .188 |
| CT entry | 310/406 (76.4%) | .663 | .200 |
| CT entry + pairs | 309/406 (76.1%) | .631 | .206 |

The primary comparison missed its 25% relative reduction target: **+4.93 percentage points** false positive rate instead, paired 95% block-bootstrap interval −15.58 to +17.00 points. Only 28 test blocks had opposite-class pairs. This is a pseudo-label metric at matched recall, not known ghost ink. Eleven test pairs had two positive labels. Both members were retained for 11, 10 and 11 of them, respectively. The AP difference does not establish a better reader.

Transfer point AP, original band → paired: PHerc0841 .420 → .424, PHerc1447 .502 → .516, PHerc0343P .392 → .430. Corresponding paired ROC-AUCs .540, .490 and .488 are near chance. No readable text gain. Each strip is a fixed 384×640 reference-rich window chosen before inference. Some pixels near input boundaries see a padded context, and the three PHerc0841 segments overlap. Treat these as local controls, not a leaderboard or whole-scroll test. [Source and crop definitions](results/controls.json). Same sigmoid scale on every prediction: [0841 w00](results/20260220213127.png), [ag896](results/20260220214732.png), [ag405](results/20260221022814.png), [1447 w058](results/w058.png), [w060](results/w060.png), [0343P](results/20250511003658.png).

## Evidence 4: Reader V3 transfer

[Fixed comparison](https://github.com/praysimanjuntak/onesheet/blob/main/src/readers/v3_protocol.json) · [all 30 results](results/v3.csv) · [paired AP intervals](results/v3.json) · [base model](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) · [published training list](https://github.com/DomRusso2/reader-v3/blob/main/train_config.json)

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

[Fixed protocol](https://github.com/praysimanjuntak/onesheet/blob/main/src/readers/core_protocol.json) · [90 per-view measurements](results/core-reader.csv) · [block intervals](results/core-reader.json)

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

For the full consumer proof, use [Flywheel 2f29a5a](https://github.com/VividhDesign/vesuvius-flywheel/tree/2f29a5aef5c02f7e8a62461e997ad97f1f950d03) with unmodified firewall and registry: `PYTHONPATH=/path/to/vesuvius-flywheel/src uv run --frozen gap_stos.py --flywheel`. Follow the [training and prediction commands](#reproduce-a-run) above and run `uv run --frozen gap_bundle.py` to build both archives.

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

Code MIT; derived labels, images and weights CC BY-NC 4.0. [Credits and terms](LICENSE). Built with AI assistance, including visual triage. No new papyrological reading is claimed.
