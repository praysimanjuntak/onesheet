# Releases

Newest first. Each release keeps its own files, commands and checksums. The newest results are on the [front page](../README.md).

## v0.22.1

Repairs. I followed the pages of v0.22.0 word for word, as a stranger would, and found nine places where the unwrapping tools gave a wrong or empty answer without saying so. Each now has a test:

- **`link_windings.py`, second run:** `--axis` and `--sense` were ignored if the windings were already counted. Now it stops and says what to delete.
- **A middle line in other voxels** was accepted. Now it stops if the line runs beside the sheets.
- **If it does not find the middle of the scroll** or the direction, it says so. In three of the nine sets of v0.20.0 it had not found the middle: PHerc0846A, PHerc0009B and PHerc0500P2. Count those again [with a line of your own](unwrapping.md#two-commands).
- **`--windings`:** holes in a finished winding shifted the numbers behind them. In [sheetwalk](https://github.com/musicowololo-source/sheetwalk)'s windings of PHerc0358, which are full of holes, that hit 12% of the points between z 9000 and 10000. In my three regions of PHercParis4 it was 1.7%, 4.2% and 1.6%, counted 250 slices at a time. Now the column of a point says how far round the scroll it lies, and holes do not matter.
- **`mask.tif` was never read,** neither for the check nor by `--cut`.
- **Nothing to link** is an error now, not an empty folder.
- **`follow_sheet.py`** drew a flat square, with full marks, for a point outside the scan. Now it stops. It also reads the packed scans of the open data (`.vcd3d.zarr`). 26 scans exist in no other form.
- **`clean_mesh.py`** refused the patches of `grow_patches.py` for PHerc0139, because their `meta.json` did not name the scan. Now it does.

## v0.22

`link_windings.py` has two new options. `--cut` saves what is good in a patch that jumps to another sheet, instead of leaving the whole patch out. For the team's fibre strips that is worth 11.8 points in a spiral fit. `--windings` takes finished windings, for example those of [sheetwalk](https://github.com/musicowololo-source/sheetwalk), instead of counting them. Numbered that way, samvsn's patches and OneSheet's in one fit score 77.9% on people's hidden points, 3.4 points more than OneSheet's alone. Also new: [three fits side by side](unwrapping.md#the-same-place-in-several-fits), and a test of [Giovanni Pellerano's corrected labels](ink.md#do-the-corrected-labels-make-better-readers). Readers trained a little further on them put their ink less than a pixel off its place, with the labels as published 10. Several sentences on these pages that said more than their numbers are corrected. Whoever follows a sheet from one point should try Kevin's [Spiral CT](https://github.com/iamwangxi/spiral-ct-init) first, it goes farther. [Notes](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.22.0)

## v0.21

`follow_sheet.py` follows one sheet from a point through the CT, also where it touches the next one, without surface predictions or a trained model. Where two unrollings of PHerc1451 part, it gives the same answer as a check by eye at 9 of 11 places and never the opposite. In AndreasHad's blind test in PHerc0139 it stayed on the sheet for 1.45 mm in the median, his own unrolling for 0.50 mm. `link_windings.py out --patches your_folder` now checks traces that other tools made: among the unchecked traces of PHercParis4, healthy ones that also pass have the fewest wrong pairs, 3.7% and 3.2%. People agree with its count: along fibres traced by hand in PHerc0332 and PHerc0139, 92.8% and 97.0% of the pairs of passing patches are the right number of windings apart. [Notes](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.21.0)

## v0.20

Two commands give a spiral fit its patches on a scroll with surface tracks (26 have them), without a graphics card. `grow_patches.py` grows them from the team's surface tracks. `link_windings.py` counts the windings with Matt Watts' lattice-unroll, leaves out patches that lie on two sheets, and tells the fitter how many windings lie between the others. In PHercParis4 fits from patches that were grown from random starts and then checked and linked this way are better than fits from the patches people checked. The starts of `grow_patches.py` have not been fitted there yet. [Notes](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.20.0)

## v0.19

**v0.19.0 · Which of the 40,782 unchecked traces are healthy.** [The list and its test](unwrapping.md#which-unchecked-traces-are-healthy) · [All of them, already cut](unwrapping.md#every-unchecked-trace-already-cut) · [Downloads and SHA-256](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.19.0)

Each unchecked PHercParis4 trace now has a health: the share of it OneSheet's cutter keeps. Over the reviewed surfaces, two points of a trace lie on different sheets 8.1% of the time, and **0.3%** for the healthy ones. In a region set aside for the test it is 19.3% and **5.6%**. Of the traces people checked and kept 86% are healthy, of the unchecked ones 33%. The cutter's recipe is unchanged. Corrected in this release: that cutting traces makes a fit better is [not proven](unwrapping.md#does-a-fit-get-better).

## v0.18

**v0.18.0 · The trace cutter, judged on a second scroll by someone else's unrolling.** [Cut your traces](unwrapping.md#cut-traces-for-a-spiral-fit) · [The test](unwrapping.md#judged-by-someone-elses-unrolling) · [37 windings of PHerc0139, already cut](https://github.com/praysimanjuntak/onesheet/releases/download/v0.18.0/onesheet-pherc0139.zip) · [Downloads and SHA-256](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.18.0)

By AndreasHad's sheet numbers, **30.5%** of the point pairs in the 37 published windings of PHerc0139 lie on different sheets. In OneSheet's pieces it is **5.5%**, with 60% of the area. The cutter now also takes traces from the 9.4 µm scan, and a piece's folder has the same number as its `onesheet_id`. The recipe is unchanged. New on the page: a default in Villa's spiral fitter [spoils surface tracks](unwrapping.md#surface-tracks-in-a-spiral-fit).

## v0.17

**v0.17.0 · Cleaner traces for a spiral fit, and Reader V5 on four scrolls.** [Cut your traces](unwrapping.md#cut-traces-for-a-spiral-fit) · [Reader V5](ink.md#reader-v5) · [Downloads and SHA-256](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.17.0)

A finer cut leaves **1.2%** of the point pairs a fitter draws on different sheets, against 8.1% in the traces as published, for a third of the area. It works on PHercParis4 and PHerc0139 and failed on PHerc1667. In a default spiral fit the unchecked traces lift the share of human annotations on the right winding from 25% to 48%, and to 49% when cut first ([a gain that could be chance](unwrapping.md#does-a-fit-get-better), corrected 24 December). Reader V5 calls **14.8%** of labelled blank papyrus ink at 80% ink recall, the best average of four readers.

## v0.16

**v0.16.0 · Fewer false sheet switches on PHercParis4.** [Check your mesh](unwrapping.md#find-sheet-switches) · [Markers for 237 public meshes](https://github.com/praysimanjuntak/onesheet/releases/download/v0.16.0/onesheet-switches-strict.json) · [Downloads and SHA-256](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.16.0)

It finds the same **77 of 156** switches as v0.15 with 35 false alarms instead of 42, because it stays silent where the public normals disagree with the mesh. A blind look at 30 random markers [failed the bar I had set](unwrapping.md#how-many-markers-are-real), and [three other scrolls failed too](unwrapping.md#other-scrolls).

## v0.15

**v0.15.1 · Find where a Paris 4 mesh jumps to another sheet.** [Check your mesh](unwrapping.md#find-sheet-switches) · [Markers for 237 public meshes](https://github.com/praysimanjuntak/onesheet/releases/download/v0.15.1/onesheet-switches-strict.json) · [How well it works](unwrapping.md#how-well-it-finds-switches) · [Downloads and SHA-256](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.15.1)

It finds about half of the known switches instead of a third. On 162 meshes it was never tuned on, it found **77 of 156** at 0.49 false alarms per 100 mm. The v0.11 detector, loosened to the same false-alarm rate, found **51**. On 587 cm² of human-reviewed surface, where every marker counts as false, it raised **271 markers instead of 416**. It still misses two thirds of the gradual switches.

## v0.14

**v0.14 · Test Rectina or run it on your own CPU.** [Download the counts and reader](https://github.com/praysimanjuntak/onesheet/releases/download/v0.14.0/onesheet-rectina.zip) · [Compare M4, M5 and M6](ink.md#rectina-score-tables) · [Check position](ink.md#reader-placement-control) · [Timings and reproduction](ink.md#rebuild-the-cpu-comparison)

**The faster format depends on your CPU.** One warm M6 tile: on our i7-14700, FP32 took **424 ms** against **1,073 ms** for Lite INT8. On our Apple M2 it was the other way round, **954 ms** against **729 ms**. INT8 is smaller on both. In the separate matched comparison, an M6 target of 4% false alarms set on other scrolls gave **0.56–22.14%** across held-out views. Use the per-view counts to check a threshold before trusting it.

## v0.13

**v0.13.1 · Sample a finished spiral fit on CPU.** [No-checkout ZIP](https://github.com/praysimanjuntak/onesheet/releases/download/v0.13.1/onesheet-spiral.zip) · [Use your own fit](unwrapping.md#sample-a-fitted-spiral-on-cpu) · [Timings, CT and controls](unwrapping.md#cpu-spiral-comparison) · [Release and checksum](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.13.1)

On six PHerc0332 checkpoints the same coordinate transforms ran **4.43× faster into spiral space and 4.41× faster back to the surface** on one Apple M2 thread. This speeds up queries, not fitting. Export a native tifxyz patch using 318 MB of a 2.27 GB FR20 checkpoint, or use the two-file accelerator with an existing Villa model.

## v0.12

**v0.12 · Split Paris 4 meshes into candidate fitting patches.** [Offline mask index](https://github.com/praysimanjuntak/onesheet/releases/download/v0.12.0/onesheet-pieces.html) · [tifxyz kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.12.0/onesheet-pieces.zip) · [Export a patch](unwrapping.md#export-fitting-patches) · [CT and controls](unwrapping.md#whole-patch-comparison) · [Checksums](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.12.0)

A trace can jump onto a neighbouring sheet and still look connected. OneSheet crops each proposed piece into a separate tifxyz folder. On **796 additional meshes**, it blocked 27.8% of the conflicting short links we could check versus 16.8% with a simple cutoff at similar area. Most conflicts remained. These are **review candidates**, not verified sheets or an improved spiral fit.

## v0.11

**v0.11 · Edge cuts and ink paths.** *For finding switches, use the newest release.* [237 mesh score maps](https://github.com/praysimanjuntak/onesheet/releases/download/v0.11.0/onesheet-cuts.zip) · [150 ink paths with CT replay](https://github.com/praysimanjuntak/onesheet/releases/download/v0.11.0/onesheet-strokes.zip) · [Results and limits](unwrapping.md#winding-evidence-and-limits) · [Downloads and SHA-256](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.11.0)

On the 162 patches added to SwitchBench-natural v1, OneSheet put an alarm near **50 of 156** known switches, versus **33** for sheetfit. The advantage came from abrupt jumps. This was a follow-up after seeing aggregate scores. Only 267/1,159 labelled transitions were cut on the full set (126/746 on the added subset). All labelled transitions were cut in 8/213 events. [Apply the cuts](unwrapping.md#apply-edge-cuts) to generate new VC3D strips without changing your mesh.

## v0.10

**v0.10 · Train an ink reader blend or run it on CT.** [Run on CPU](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-reader.zip) · [Training pairs](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-fusion.zip) · [Score all four scrolls](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-field.zip) · [All downloads and SHA-256](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.10.0)

On all eight evaluation windows, fitting the five reader weights on a different scroll improved average precision over simply averaging those same readers. At 256px the two-scan fit reduced the equal-scroll false-positive rate from **20.23% to 18.22%** at 80% recall. It costs five reader passes. It did **not** beat the single-scan fit on mean AP or stock Argus everywhere. [Run on your own CT](ink.md#run-fusion-on-ct) · [Both fits, stronger 384px controls and losses](ink.md#fusion-transfer).

**CPU export check:** [Try one chip](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-chip.zip) · [Compare Intel and Apple](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-portable.zip) · [All full windows](ink.md#field-full-window-replay). [Archie's vesuvius-lite now uses OneSheet](https://github.com/archie-fox/vesuvius-lite/blob/v0.6.0/vesuvius_lite/bench.py#L47-L58). His DynConv fix narrowed the mean absolute AP gap from FP32 by 81% on the four-scroll test. This measures fidelity to FP32, not an 81% improvement in ink detection.

## v0.9

**v0.9 · Compare ink readers on the same CT.** [Bench Mini](https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-bench-mini.zip) · [Full benchmark](https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-bench.zip) · [Halo training data](https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-halo.zip) · [All adapters and replay](https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-halo-reader.zip) · [Checksums](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.9.0)

**[FP32 vs INT8 on identical inputs](ink.md#fp32-and-int8-pairs)** · [Download all 40 pairs](https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-bench-pairs.zip). On one crop, two maps correlated at 0.9884 but differed by 4,004 false positives at matched recall. The mean change was much smaller. Inspect the errors and reproduce the comparison with NumPy.

Start with [eight 256px chips and five CPU readers](ink.md#bench-mini). For a real comparison, [score your own maps](ink.md#bench-full) on **15,679,236 annotated positions across four scrolls**, no PyTorch or checkpoint required. Keep these evaluation data out of training. [Halo](training.md#halo-training-data) adds real 384px context on a separate scroll. [Our matched trial](ink.md#halo-reader-v3-trial) found a small benefit from filtering V4 labels over uncertainty, but neither seed established a replacement for stock Reader V3.

## v0.8

**Try Rescue without setup:** [Offline viewer · 6 MB](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-rescue.html) · [Six training crops · 1.8 MB](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-rescue-sample.npz) · [Sample code](training.md#try-six-training-crops)

**v0.8 · [Rescue native targets (24 MB)](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-rescue-targets.zip) · [Complete CT kit (608 MB)](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-rescue.zip) · [Reader V4 comparison](training.md#which-v4-labels-should-you-ignore) · [Downloads and SHA-256](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.8.0)**

Train on 1,187 public PHerc0814 CT crops with paired V4 targets. At the same local ink and blank counts, the finer scan identified **38,512 more wrong V4 labels** than V4 uncertainty on 296 annotated crops of two other scrolls. This is a comparison of labels against public annotations, **not** an improved reader checkpoint.

**[Reader V3 downstream test](ink.md#reader-v3-paired-transfer)** · [Adapters, references and offline replay](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-rescue-reader.zip) · [SHA-256](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-rescue-reader.zip.sha256). Filtering beat the matched uncertainty fine-tune on AP in seven of eight public views. Neither fine-tune beat stock consistently. Keep stock as the baseline.

[Start with the paired V4 masks](training.md#start-with-the-paired-v4-masks) · [Native Zarr and STOS](training.md#rescue-training-targets) · [PHerc0500P2 NPZ](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-0500p2.zip) · [PHerc0814 NPZ](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-0814.zip) · [BlankCheck](https://github.com/praysimanjuntak/onesheet/releases/download/v0.8.0/onesheet-blankcheck.zip)

## v0.7

**v0.7 · [CT-checked gap training](https://github.com/praysimanjuntak/onesheet/releases/download/v0.7.0/onesheet-gaps.zip) · [Four matched STOS arms](https://github.com/praysimanjuntak/onesheet/releases/download/v0.7.0/onesheet-gap-stos.zip) · [Filter your own offsets](training.md#screen-existing-offset-negatives) · [Transfer results](training.md#four-arm-3d-transfer-test)**

How do you add negative labels near an ink stroke without declaring another sheet blank? Compare blind offsets and two CT-checked alternatives in the same small CT regions at the same signed distances. All use the same 1,056,347 base labels. Each extra treatment adds 21,375 candidate negatives. The [1,308 Flywheel checks](../results/gap-consumer.json) verify target alignment, not model accuracy. **Result:** near-ink negatives helped AP on PHerc0841 but hurt PHerc1447. They are experimental, not a recommended replacement.

## v0.6

**v0.6 · [Train on 82,411 native 3D patches](https://github.com/praysimanjuntak/onesheet/releases/download/v0.6.0/onesheet-matched-3d.zip) · [SHA-256](https://github.com/praysimanjuntak/onesheet/releases/download/v0.6.0/onesheet-matched-3d.zip.sha256) · [Paired targets and results](training.md#native-3d-matched-training)**

Train with either label on exactly the same voxels. The kit pairs original and registered Reader v2 targets at 1,056,349 positions, includes a sample of raw CT patches and four fitted models, and lets you test them on two other scrolls without downloading scans. These are reused public positions, not new hand annotations. [Just the paired STOS files](training.md#matched-stos-targets).

**What worked:** on [nine reference views](../results/core-check.json), registration reduced label disagreements from 1,058,444 to 1,001,616 on the same 9,712,750 pixels. **What didn't:** the small 3D model trained on registered targets did not improve on both scrolls. Use the kit for training and controlled comparisons, not as a replacement reader.

## v0.5

**v0.5 · [Train on 1,131,217 CT profiles](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/onesheet-rays.zip) · [Native STOS for Flywheel](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/onesheet-native-stos.zip) · [Paired evaluation profiles](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/onesheet-rays-duet.zip) · [Depth experiment](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/onesheet-depth.zip) · [Hashes](https://github.com/praysimanjuntak/onesheet/releases/download/v0.5.0/SHA256SUMS)**

The new profile data let you train a small ink classifier on CPU without fetching any scan. The native target pack lets you train a 3D reader on the corresponding CT cubes. These are **new representations, not additional manual annotations**. The depth experiment did not establish a better reader. Keep Soft at its original position for general use. The original 9B experiment is unchanged.

## v0.4

**Train:** [46 weighted masks and 950,153 STOS targets](https://github.com/praysimanjuntak/onesheet/releases/download/v0.4.0/onesheet-soft.zip) · [Matched PHerc0009B experiment](https://github.com/praysimanjuntak/onesheet/releases/download/v0.4.0/onesheet-9b.zip)  
**Compare:** [Offline visual explorer](https://github.com/praysimanjuntak/onesheet/releases/download/v0.4.0/onesheet-duet.html) · [CPU scoring kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.4.0/onesheet-duet.zip) · [All downloads and hashes](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.4.0)

An ink detector can score better by erasing strokes. OneSheet v0.4 lets you give uncertain edges less weight instead of discarding them, and check whether a method that reduces false positives on one surface also erases ink on the other.

**Soft** retains the full 618.8M-pixel support of Native. On 12 reference views it assigned 18.1% less weight to incorrect labels than uniform weighting with the same class budgets. It retained 2.1× as much correct narrow-stroke weight as the harder Core interior filter, at lower precision. **These are label results.** The two-seed decoder experiment did not beat unmodified Reader V3.

**Duet** pairs 207,417 nearby, separately annotated locations on PHerc0841 and PHerc1447. On PHerc0841, switching from Reader V3 to Argus V3 at 80% recall reduced blank-neighbor errors from 7.47% to 6.67%, but recovery of **both** inked points fell from 64.41% to 52.55%. On PHerc1447 the tradeoff reversed. These are not 207,417 independent letters or confirmed consecutive wraps.

![Paired reference crops, native CT and two surface readers](../results/duet.png)
