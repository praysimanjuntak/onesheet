# Ink: comparing and running readers

## Reader V5

![Blank papyrus called ink by Reader V3, Rectina M6, Argus V3 and Reader V5 on four scrolls](../results/readers.png)

[Reader V5](https://github.com/DomRusso2/reader-v5) by Domenico Russo came out on 22 December 2026. I ran it on the same eight windows and 15,679,236 labelled positions as every reader below. None of the four scrolls is in its training data, by its author's list.

| At 80% ink recall | Blank called ink | Average precision | ROC AUC |
|---|---:|---:|---:|
| Reader V3 | 19.99% | 0.7708 | 0.8857 |
| Rectina M6 | 17.31% | 0.7827 | 0.8979 |
| Argus V3 | 17.16% | 0.7835 | 0.8957 |
| KALAMOS S | 15.85% | 0.7958 | 0.9029 |
| **Reader V5** | **14.78%** | **0.8149** | **0.9121** |
| KALAMOS L, whose parent model had learned from PHerc0841 | 12.24% | 0.8418 | 0.9239 |

- **It has the best average of the five readers that had seen none of these scrolls.** By the [rule fixed before it ran](https://github.com/praysimanjuntak/onesheet/blob/0c0984994c15998c5904a27e1e09f79f213fc682/src/bench/reader_v5_protocol.json), it is better than Reader V3 (all four scrolls) and Rectina M6 (three of four). Against Argus V3 it wins two scrolls and loses two, so I don't call it better than that one.
- **It is not best everywhere.** On PHerc0841 view 20260220214732 it called 31.6% of the blank ink, the worst of the five. Argus V3 had 25.7%.
- **KALAMOS L is better still, but it knew one of the scrolls.** I ran AndreasHad's large reader [as he released it](https://github.com/AndreasHad04/kalamos/tree/71620198cf2fcc7343b2b3a28df5ceb3c1fefd0d) and get 12.2%, as he reports. **Don't use it for the 3D ink prize:** a part of it learned from the reserved thirds of prize scrolls, and its author says that the rules forbid it there. A version without these parts [is to come by 10 January](https://discord.com/channels/1079907749569237093/1586091978758815744/1586731808454873191). Its weights are CC BY-NC 4.0. Its parent model, Studio by Priyank Aranke, had learned from PHerc0841, so I also leave that scroll out: on the other three it calls 11.6% of the blank papyrus ink, Reader V5 13.1%. It is ahead on PHerc0306B (4.3% against 5.7%) and PHerc0846B (3.1% against 6.5%), and level on PHerc1447 (27.3% against 27.2%). The price is time: 6 to 14 minutes for a full window, on a 12 GB card that other jobs were using too, with 2.7 GB of its memory. [All its scores](../results/kalamos-l.json)
- **KALAMOS S comes second among those that had seen none.** I ran AndreasHad's small reader [as he released it](https://github.com/AndreasHad04/kalamos/tree/71620198cf2fcc7343b2b3a28df5ceb3c1fefd0d) and get 15.9%, he reports 15.8%. On PHerc0841 it is the best of these five (16.2%), on PHerc1447 it is behind Reader V5 (33.1% against 27.2%). It is under the MIT licence. [All its scores](../results/kalamos-s.json)
- **Somebody else gets the same numbers.** AndreasHad ran this test on 25 December with the script as it is. His page on [KALAMOS](https://github.com/AndreasHad04/kalamos) says that it gives him the numbers from here for Argus V3 and Reader V5. For his own readers he reports 12.2% (KALAMOS L, whose parent had learned from PHerc0841) and 15.8% (KALAMOS S, which had not).
- **Somebody built a study on it.** For [QuietInk](https://github.com/Ammar-S-Malik/QuietInk) arsenic trained 21 models to see if blank backs in the training make a reader mark less false ink. The three windows of PHerc0306B and PHerc0846B from here were his fresh test scrolls. The backs did not help, in any setting he tried.
- **And somebody measured his own readers with it.** On 26 December Lucas ran all eight windows with his MIT-licensed readers [TriGeoInk3D](https://github.com/laoniandisko/trigeo-ink-3d), with the script as it is. He says that one scroll, PHerc0306B, was partly in their training. On the other three he reports 17.2% to 18.2% on PHerc0841, 31.3% to 34.7% on PHerc1447 and 10.0% to 14.0% on PHerc0846B, depending on the set of models. These are his numbers, I have not run his models.
- **A browser tool was checked against it.** pifulicaa's [InkTab](https://github.com/pifulicaa/inktab) finds ink in a browser tab, with nothing to install. To see if Reader V5 reads the same there, he ran five of the eight windows. His numbers differ from these by at most 0.02 points. On all eight windows he tested if reading several depths helps. For Argus V3 it doesn't (17.4% with three depths, 17.2% with one), for Reader V3 only a little (19.8% against 20.0%).
- **Set the threshold on the surface you read.** For Reader V5, one chosen for 4% false alarms on the other three scrolls gave 0.1% to 27% on the fourth.
- **Check the layer order.** Its automatic check was right on six windows and undecided on two, never wrong. Read from the wrong side, it called 70% of the blank ink.

These are its author's defaults: one pass, 384-pixel tiles, half overlap, scale 1. His extra passes and depth settings may do better. Rectina M6 has 17.23% with that same overlap. The CT is the released Bench plus two layers on each side, and the middle 17 match it byte for byte. Four scrolls are too few for a claim of significance. The PHerc0841 labels are letters that the team painted by hand on the 2.4 µm scan, and the PHerc0306B ones were corrected by hand.

![One spot per scroll: CT, labels, Reader V3 and Reader V5 with their false alarms in red](../results/reader-v5.jpg)

The spots are centred on the [Bench Mini](#bench-mini) crops, chosen before Reader V5 existed. [Every window](../results/reader-v5.json) · [Counts for any threshold](../results/reader-v5-counts.npz)

To repeat it from a checkout, with [his repository](https://github.com/DomRusso2/reader-v5/tree/6b9b3d21120c688786dc6e27746963b84d508aae), his weights and the Bench labels in `data/bench/labels`:

~~~bash
uv run run.py reader_v5.py fetch
uv run run.py reader_v5.py read --code reader-v5 --weights reader-v5.pt
uv run run.py reader_v5.py score
~~~

The `read` step needs PyTorch. With `--batch 2` it read all eight windows from both sides in 15 minutes, on a 12 GB card that another job was using too.

## Rectina score tables

[Download OneSheet Rectina](https://github.com/praysimanjuntak/onesheet/releases/download/v0.14.0/onesheet-rectina.zip) · [Checksums](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.14.0) · [Fixed export protocol](https://github.com/praysimanjuntak/onesheet/blob/a10b44fb2a19dabdf539f631b7c9ea5aa21e9108/src/bench/rectina_protocol.json)

In the extracted kit, reproduce the score comparison or choose a different recall. No model, CT download or GPU needed. The second command reproduces AP, ROC AUC and FPR at 80% recall before printing the requested rates. The third writes the local and held-scroll tables.

~~~bash
shasum -a 256 -c SHA256SUMS
uv run --no-project --with numpy python rectina_counts.py --recall .90
uv run --no-project --with numpy python rectina_counts.py --budgets
~~~

![Matched reader error rates and the separate Lite export comparison](../results/rectina.png)

**Export fidelity.** In response to [Archie Fox](https://discord.com/channels/1079907749569237093/1583629269102497884/1584936716337291374), I compared [vesuvius-lite v0.8.0](https://github.com/archie-fox/vesuvius-lite/releases/tag/v0.8.0) against each original [Giovanni Pellerano checkpoint](https://huggingface.co/evilaliv3/rectina/tree/237afe255f8bc31ba10c8e8b2f751cba47ba4b70). Both run on ONNX Runtime CPU with identical, supplied-order CT, 17 planes, native tile size, 75% stride, terminal edge alignment, robust MAD and Hann blending. No TTA, antiflood or fitted calibrator. Unlike Mini, use **all eight full windows**, not just eight 256px crops. Equal views within scroll, then equal scrolls. Absolute differences are taken before averaging.

| Reader | Tiles | AP FP32 → INT8 | Mean absolute AP gap | Outside Mini context: sites / AP gap |
|---|---:|---:|---:|---:|
| M4 · 256 | 718 | .77281 → .77235 | .00086 | 14,373,501 / .00080 |
| M5 · 128 | 2,314 | .73927 → .73944 | .00060 | 14,686,254 / .00179 |
| M6 · 384 | 405 | .78273 → .78224 | .00097 | 13,366,051 / .00108 |

AP fell on 12/24 full pairs. M6 on PHerc0846B lost the most (.75983 → .75736; **2,804 additional false positives at 563,121 true positives**). On PHerc1447 w058, M6 added 10,651 false positives at the FP32 threshold but removed 2,165 at matched recall. Outside Mini, remove all positions covered by any tile touching the original chip. This leaves no ec view at 256 or 384; M5 retains 23,074 sites there and loses .00999 AP. A small mean is not a guarantee on a new patch. [Per-view rows](../results/rectina.csv) include unrounded counts and fixed thresholds separately from the rounded ranking metrics.

**Choosing an operating point.** Following [Victoria De Vore's question about false alarms](https://discord.com/channels/1079907749569237093/1572127032295432304/1577075319351943219), these are the fractions of reference ink recovered at each cap on labelled non-ink. First three rows use the settings above. Last two use the same 825 tiles, 384px / stride 192. All FP32. Reference non-ink on annotated segments is not guaranteed blank papyrus; we did not test PHerc1218 here.

| Reader | 1% | 2% | 4% | 8% |
|---|---:|---:|---:|---:|
| M4 native | 34.25% | 43.53% | 53.92% | 66.59% |
| M5 native | 30.51% | 39.62% | 49.97% | 61.76% |
| M6 native | 34.98% | 44.60% | 57.35% | 70.03% |
| Reader V3 matched | 34.27% | 44.94% | 54.69% | 66.27% |
| M6 matched | 35.16% | 45.66% | 58.12% | 70.09% |

These thresholds use each view's own labels. **Do not transfer them blindly.** As a follow-up, choose the most permissive 16-bit threshold satisfying the mean cap on the other three scrolls, then apply it unchanged. At a nominal 4% for matched M6, the held-out FPR averaged 6.90% and ranged from 0.56% on w060 to 22.14% on ec. On 0846B only 1.06% of non-ink lit up, but recall fell from 63.41% to 28.38%. [Every fold and threshold](../results/rectina-budgets.csv).

**Marking a fixed share of each view isn't reliable either.** It needs no labels, so we [fixed a pass mark first](https://github.com/praysimanjuntak/onesheet/blob/fc1f328ee430599c2ef6c56180241035e1b1b2ff/src/bench/share_protocol.json): learn the share on the other three scrolls, then miss the 4% target by at most 2× typically and 3× at worst. It typically missed by less than a fixed threshold (2.0–2.4× vs 3.3–3.9×) but failed on all three tests, with worst cases of 3.9× to 16×. [Every view](../results/share.json). Set the operating point on the surface you are reading.

In the ZIP, `results/rectina-counts.npz` maps `model/subset/sid` to uint32 counts [FP32 or DynConv, non-ink or ink, score 0…65535]. The two `placement-*.npz` files map each sid to [class, score] for the matched FP32 readers. Keep ties intact. Counts support new thresholds and reweighting, not pixel correspondences, ensembles or spatial exclusions. Evaluation only, no spatial ink maps. MIT code, CC BY-NC 4.0 data. See [credits and terms](../LICENSE).

## Reader placement control

On [the fixed 384px grid](https://github.com/praysimanjuntak/onesheet/blob/22c46f9d59a640b94bece15e33df2389e9c2ee0b/src/bench/placement_protocol.json), M6 reduced the non-ink FPR at ≥80% recall versus Domenico Russo's Reader V3 on 7/8 windows (19.99% → 17.23% equal-scroll; the loss is 0841 view 20260221022814). AP improved in six views, .77081 → .78382 overall. PHerc0306B: 8.46% → 4.90% FPR. PHerc0846B: 12.36% → 9.55%, but AP slipped .75979 → .75940. Historical [v0.10 Argus V3](https://github.com/praysimanjuntak/onesheet/blob/v0.10.0/results/fusion-native.json) gave .78347 AP / 17.16% FPR with a different backend. Not a new leaderboard. These are public references; the four test scrolls are absent from the [M6 card's training list](https://huggingface.co/evilaliv3/rectina/blob/237afe255f8bc31ba10c8e8b2f751cba47ba4b70/m6/README.md), not a guarantee of blindness.

**Would M6 find anything both M4 and V3 miss?** On 0846B z11, a supplementary repeat at identical 384px inputs (non-native for M4) put each reader at ≤1% FPR. M6 alone recovered fewer ink pixels than V3 (193,058 vs 228,427). But M6 added 13,273 labelled ink and 4,925 labelled non-ink pixels neither other reader called. At 4% those additions were 11,409 and 19,446. A union increases the false-alarm budget. [All counts](../results/placement-overlap.json).

**Is the old 7px registration error visible in predictions?** [Giovanni's observation](https://discord.com/channels/1079907749569237093/1584692989471756418/1584931315843600415) concerns [Villa #2243](https://github.com/ScrollPrize/villa/issues/2243). On 56 matched tiles outside Mini, we rotated the input 180° in plane, undid the rotation on the output, and measured half the displacement by normalized correlation. This isolates a component tied to the image axes. No reference label supplied the alignment. The small ec window had no eligible tile.

| Estimate, positive down/right | Row px | Column px |
|---|---:|---:|
| Reader V3 half-displacement | +1.95 | +1.98 |
| M6 half-displacement | −0.004 | +0.03 |
| Direct upright V3 relative to M6 | +1.53 | +2.30 |

Medians within views, then means within and across scrolls. Opposite planted ±7px offsets were recovered within 0.043px per aggregate axis. Individual tiles vary: 16/56 V3 and 1/56 M6 estimates reached 4px on at least one axis. [Individual measurements](../results/placement.csv) · [Controls and grouped results](../results/placement.json). This does **not** establish absolute position, detect errors that turn with the sheet, or isolate a training effect. Don't translate maps based on this table.

The V3 direction matches [the label error](https://github.com/ScrollPrize/villa/issues/2243): a plain resize draws labels about 7.4px too far down and right, and V3's bias is about a quarter of that. Giovanni [placed his own labels with the offset corrected](https://github.com/ScrollPrize/villa/issues/2243#issuecomment-6541244201), which fits M6 showing none. Neither proves the cause. A [test with moved labels](#do-misplaced-labels-move-the-ink-on-new-scrolls) shows that labels alone can do it. **Moving V3's maps back by 2px was not confirmed** by reference masks in a [test fixed in advance](https://github.com/praysimanjuntak/onesheet/blob/20c617c688519c16440f08956effd606c3aa2f88/src/bench/align_protocol.json): mean AP +.0005 (95% interval −.0008 to +.0026), better on 0841 and 0846B, no gain on 1447, worse on 0306B. [Every view and control move](../results/align.csv). The plan also listed a descriptive table of every move from −8 to 8 px. I did not run it. The earlier [mask corrections](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.1.0) concern labels, not a shift to apply to predictions.

## Do misplaced labels move the ink on new scrolls?

**Yes. A reader copies the place of its labels, also on scrolls it has never seen.** Giovanni Pellerano [noticed it first](https://discord.com/channels/1079907749569237093/1584692989471756418/1584931315843600415), when he measured his own readers. Here only the place of the labels differs. I took his Rectina M6, which draws its ink in the right place, and trained it on for 400 steps on two scrolls: once with the labels as published, once with all of them moved 7 pixels down and right, the error of [Villa issue 2243](https://github.com/ScrollPrize/villa/issues/2243). Then I tested on two other scrolls, and the other way round, two readers each time:

| Rectina M6, trained on with | After 0841 and 0846B: too far down / right | After 1447 and 0306B: too far down / right | Average precision | Blank called ink at 80% recall |
|---|---:|---:|---:|---:|
| M6 as released, not trained on | +0.1 / +0.2 | 0.0 / 0.0 | 0.784 | 17.3% |
| Labels as published | −3.1 / −0.2 | +0.5 / +0.6 | 0.689 | 27.9% |
| Half of them moved | −0.8 / +1.1 | +2.1 / +2.7 | 0.685 | 27.7% |
| All moved | +0.6 / +3.9 | +7.2 / +7.3 | 0.667 | 29.8% |
| Labels as published, crops turned and flipped | −0.4 / +0.3 | −0.1 / +0.4 | 0.726 | 23.4% |
| All moved, crops turned and flipped | −0.5 / +0.5 | −0.1 / +0.2 | 0.727 | 23.3% |

![Papyrus of a scroll neither reader had seen, with the outline of the ink that both draw. The outline of the reader trained on moved labels lies further down and right](../results/moved-labels.jpg)

*The tile of the test scrolls with the most labelled ink, read by two readers that differ only in the place of their training labels.*

- **Moved labels, moved ink.** With all labels 7 pixels further down and right, the ink on new scrolls moves by +3.7 and +4.1 pixels in one half of the test and +6.7 and +6.7 in the other, after only 400 steps. Between single pairs of readers it is 2.9 to 7.2 pixels. With half of them moved it is +2.4 and +1.3, and +1.6 and +2.1.
- **Turn and flip the training crops at random.** With every label moved, the ink then differs by only −0.1 and +0.2 pixels in one half of the test and −0.1 and −0.2 in the other. Such readers also call less blank papyrus ink on new scrolls than those trained on upright crops, 23.3% instead of 29.8% with moved labels, 23.4% instead of 27.9% with the published ones. Villa's [training code](https://github.com/ScrollPrize/villa/blob/main/vesuvius/src/vesuvius/ink_detection/data/augmentations.py) can do this. If you use a script of your own, check it.
- **Real errors are copied, too.** With the labels as published the reader is off by −3.1 and −0.2 pixels after training on 0841 and 0846B, and by +0.5 and +0.6 after 1447 and 0306B. These labels are not quite in place themselves, see [below](#where-the-labels-of-onesheet-bench-lie).
- **It is no way to a better reader.** All these readers mark more blank papyrus as ink on new scrolls than M6 as released. They answer this one question and are not for reading.
- **All four claims held.** [Plan](../src/winding/plans/misplaced-labels.md), fixed after a pilot and before the test.
- **How it is measured.** Every tile is read upright and upside down. Half the shift between the two is how far the reader draws from the right place, no label is needed for that. On made-up papyrus a planted shift of 7 pixels comes out as 7.1.
- **What did not work.** In a first try I trained small readers from nothing. On new scrolls they saw no ink at all, so there was nothing to measure.
- **Limits.** Four scrolls, a planted error, a short training. An error that turns with the sheet stays invisible to this measure. [Script](../src/winding/plans/misplaced-labels/misplaced.py) · [every reader](../results/misplaced-labels.json)

### Where the labels of OneSheet Bench lie

**They are a few pixels off, too, if you believe two readers.** I slid a reader's map over the labels of each window and looked where ink and blank are told apart best. Two readers agree on it, by half a pixel in the median:

| Window | Labels too far down / right, by M6 | the same by Reader V3, corrected by its own shift |
|---|---:|---:|
| PHerc0841 20260220213127 | −2.1 / +1.0 | −5.3 / +1.1 |
| PHerc0841 20260220214732 | −2.4 / −3.6 | −2.1 / −2.8 |
| PHerc0841 20260221022814 | −6.3 / −0.3 | −8.3 / +1.8 |
| PHerc1447 w058 | +2.6 / +0.7 | +2.8 / +2.5 |
| PHerc1447 w060 | −0.4 / −0.4 | −0.9 / +1.3 |
| PHerc0306B ec_11_994172024_19_22 | +5.8 / +3.2 | +6.3 / +3.6 |
| PHerc0306B w074_retraced | −0.2 / +1.5 | +1.0 / +1.7 |
| PHerc0846B z11_hand_strokes_v1 | −5.2 / −1.0 | −5.0 / −1.5 |

- **They are drawn by hand and rough.** Quarters of one window differ by 10 pixels and more. So these are means, no recipe to move labels. And both readers could share an error.
- **It fits an older result.** [Moving Reader V3's maps back by 2 pixels](#reader-placement-control), so up and left, had helped on 0841 and 0846B, brought nothing on 1447 and hurt on 0306B. On the first two the labels lie too high, on 0306B too low or too far right.
- **It does not decide between these two readers.** Blank called ink at 80% recall, mean of the scrolls: M6 17.1% and V3 19.5% with the labels as they are, 16.7% and 19.2% with the labels moved to where M6 draws the ink. (A border of 16 pixels is left out here, so the numbers are a little lower than in the tables above.)
- **Use the Bench to compare readers, not to judge to a pixel where the ink is.** [Every window](../results/label-place.json) · [Script](../src/winding/plans/misplaced-labels/label_place.py)

## Do the corrected labels make better readers?

**They put the ink in its place, on all four test scrolls. The eye for it stays as it was.** Giovanni Pellerano found that 59 of the 87 published training segments had to be moved, 57 of them by about 10 pixels. On 28 December he [gave away corrected labels](https://huggingface.co/datasets/evilaliv3/vesuvius-supervised-labels), and [his article](https://github.com/evilaliv3/vesuvius-challenge/tree/main/results/b97b102d-misplaced-ink-labels) says that no full training on both sets has been run. This is a small one, from the same day. Two released readers learned on for 400 steps from the same 319 pieces of five scrolls, once with the labels as Domenico Russo [published them](https://huggingface.co/datasets/domenicor046/reader-v2-labels), once with the corrected ones, three times each. Then they read the eight windows of OneSheet Bench, four scrolls they had never seen:

| Reader | Trained further with | Ink off its place | Average precision | Blank called ink at 80% recall |
|---|---|---:|---:|---:|
| Reader V3 | nothing, as released | 2.6 px | 0.772 | 19.7% |
| | the published labels | 9.9 px | 0.710 | 25.7% |
| | **the corrected labels** | **0.6 px** | **0.736** | **24.0%** |
| Rectina M6 | nothing, as released | 0.1 px | 0.784 | 17.3% |
| | the published labels | 10.8 px | 0.714 | 26.4% |
| | **the corrected labels** | **0.7 px** | **0.739** | **23.9%** |

![Papyrus of a scroll neither reader had seen, with the outline of the ink that both draw. The outline of the reader trained on the labels as published lies further down and right](../results/real-labels.jpg)

*The tile of the four test scrolls with the most labelled ink, read by Rectina M6 after the one and after the other training.*

- **Every pair says the same.** Within a pair both readers saw the same crops in the same order. Six pairs on four scrolls make 24 comparisons, and the corrected labels win all 24. The gain in average precision runs from 0.010 on PHerc1447 to 0.033 on PHerc0846B.
- **Both find ink equally well.** Move the maps back by the distance they are off, and the readers trained on the published labels score 0.733 and 0.737, the others 0.736 and 0.738. The corrected labels then win 18 of the 24 comparisons, by 0.002 on average. So a reader trained on misplaced labels is not lost: [measure](../src/winding/plans/misplaced-labels/misplaced.py) how far it is off and move its maps.
- **Train on the corrected set.** It costs nothing, and the letters land where they are.
- **None of the twelve is a reader to use.** All read worse than the two released ones. A short training on 319 pieces unlearns more than it teaches. It answers this one question.
- **All three claims held.** I wrote the [plan](../src/winding/plans/two-label-sets.md) before the first training, but it went online only together with the results, so nobody else can check that.
- **An older test of mine went the other way.** Reader V3, trained further with labels that I had put back myself, scored 0.695, with the originals 0.698. On both windings of PHerc1447 that loss is larger than chance ([training](training.md#evidence-4-reader-v3-transfer)). Its crops were turned and flipped at random. That hides a shift, but it does not explain the loss.
- **Somebody else found no clear gain either.** Argus V3 trained further on moved-back labels [gains 0.002 in AUC on PHerc1447](https://github.com/ScrollPrize/villa/issues/2243#issuecomment-8150851591) (95% range −0.007 to +0.010). That training also left out weak labels and one scroll.
- **Limits.** Crops were not turned or flipped, and [turning them hides such an error](#do-misplaced-labels-move-the-ink-on-new-scrolls). M6 had learned from the corrected labels of these segments before, V3 from the published ones. The labels of the Bench are [a few pixels off themselves](#where-the-labels-of-onesheet-bench-lie). [Scripts](../src/winding/plans/two-label-sets/) · [every reader](../results/real-labels.json)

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

One middle eligible tile per view, two timed runs per arm in rotating and reversed order, median of eight within-view means. On the i7, FP32 was faster on all 24 inputs. M6 switching precision alone: 2.24× median paired speed ratio, plus 1.13× for histogram normalization on FP32. On the M2, INT8 was faster on 22 of 24 with the same normalization, by a median 1.3× for M5 and M6. That Mac was running other work and its repeats differed by 1.1–1.5×, so trust the direction more than the ratio. The raw [i7](../results/lite-tile.json) and [M2](../results/lite-tile-m2.json) pairs include process CPU-seconds per nominal output megapixel (stride² per tile), not wall time per physical cm². No model loading, export, I/O, sigmoid or stitching in these times.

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

For your own image, replace the CT path with a native, flattened, centered **uint8 [17,H,W]** NumPy array in the readers' depth order. H and W must each be ≥256. See [the input manifest](../results/bench-cases.json) for the demo origin and layer sources. No automatic flipping, depth search or threshold. Both commands write a new float32 [H,W] array of ink scores in [0,1]. The sample is for evaluation only, not training.

The method fits **five weights**, not a new backbone. It improves the equal-weight five-reader baseline here, but costs five passes and doesn't consistently beat stock Argus. [All comparisons and limitations](https://github.com/praysimanjuntak/onesheet/tree/v0.10.0#fusion-transfer). Credit Vesuvius Challenge, Vincent Lemonnier and contributors, ruiconte, Domenico Russo, ScrollPrize and archie-fox. MIT code; CC BY-NC 4.0 derived data and fitted weights; see [LICENSE](../LICENSE).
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

**256px** · [Every view](../results/fusion.csv) · [All metrics](../results/fusion.json). ONNX Runtime CPU, z-score. The two-scan fit made **253,712 fewer false-positive calls** than the five-reader mean (2,779,524 vs 3,033,236). True positives: 2,959,989 vs 2,959,988, including ties. Raw pooled calls are not independent annotations or the equal-scroll metric. Both fits still trail 384px stock Argus on AP and FPR.

| PHerc | Argus V3 | Equal five | Single-scan fit | Two-scan fit |
|---|---:|---:|---:|---:|
| 0841 | 0.75868 / 21.41% | 0.74477 / 23.47% | 0.75541 / 21.51% | 0.75598 / 21.32% |
| 1447 | 0.67980 / 35.00% | 0.67343 / 35.96% | 0.68052 / 34.48% | 0.68074 / 34.24% |
| 0306B | 0.88711 / 7.47% | 0.92604 / 5.75% | 0.93170 / 4.77% | 0.93298 / 4.49% |
| 0846B | 0.75209 / 12.35% | 0.74530 / 15.73% | 0.75871 / 12.99% | 0.75627 / 12.84% |

![Same four crops, primary CPU fits and controls](../results/fusion.png)

**384px** · [Locked follow-up](https://github.com/praysimanjuntak/onesheet/blob/a0adbda5c7294a54860145835bda62c6cfb1d22d/fusion_native_protocol.json) · [Every view](../results/fusion-native.csv) · [All metrics](../results/fusion-native.json). After seeing 256px outcomes, we applied **unchanged coefficients** to native maps. CUDA FP16 inference, percentile clipping, median/MAD normalization, 192 stride, Hann blend, no test-time augmentation. This changes several things, not just crop size. We reused both original 384px stock maps and ran the other three checkpoints on the same tiles. This compares five passes with one, not equal compute against an augmented single reader.

| PHerc | Argus V3 | Equal five | Single-scan fit | Two-scan fit |
|---|---:|---:|---:|---:|
| 0841 | 0.76781 / 19.14% | 0.75819 / 20.77% | 0.76653 / 19.20% | 0.76651 / 19.12% |
| 1447 | 0.68853 / 34.27% | 0.68179 / 34.41% | 0.68796 / 33.43% | 0.68737 / 33.28% |
| 0306B | 0.92534 / 4.29% | 0.94004 / 4.20% | 0.94852 / 3.15% | 0.94976 / 2.99% |
| 0846B | 0.75220 / 10.94% | 0.76237 / 12.33% | 0.77065 / 10.99% | 0.76579 / 10.98% |

Relative to stock Argus the two-scan AP gains came from 0306B and 0846B, **not 0841 or 1447**. Relative to the single-scan fit it made **12,515 fewer false positives** (2,599,331 vs 2,611,846), with the same TP count in every view (2,959,988 total), but mean AP fell by 0.00106. The FP reduction was not uniform: the small ec view had 89 more. Recall is matched by construction, not by a threshold learned on training data.

![Same four native regions including local failures](../results/fusion-native.png)

The pictures show the same four fixed 256px regions, not a search for favorable differences. Thresholds come from entire views. For the offline replay in `onesheet-field`:

~~~bash
uv run --no-project --with numpy python fusion_score.py
uv run --no-project --with numpy python fusion_score.py --native
~~~

The second command reads five uint16 score vectors per view in `data/native-fusion`. The same weights and model order are used for both. [Fit your own](https://github.com/praysimanjuntak/onesheet/tree/v0.10.0#fusion-training-data).

## Field full-window replay

[OneSheet Field](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-field.zip) · [Fixed plan](https://github.com/praysimanjuntak/onesheet/blob/b5472d9d625c997dccce275046127dbc143bc66c/field_protocol.json) · [Every reader and view](../results/field.csv) · [Decision and guard](../results/field.json). No model downloads for scoring. In the extracted `onesheet-field` directory (Python 3.12+):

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

![ink_9um on four regions chosen from reference support only](../results/field.png)

The four examples maximize minority-label count outside Mini context, ties by view ID then row and column. [Native locations](../results/field-examples.json). The **largest static AP loss**, selected afterwards, was Argus V3 on 0846B. At 563,121 TP, static added 54,318 FP and DynConv still added 7,737 relative to FP32.

![Post hoc highest full-view AP loss](../results/field-worst.png)

`data/field/<reader>/<sid>.npy` is float32 [3,N], in FP32 / static / DynConv order, raster order of nonzero labels in `data/bench/labels/<sid>.npy` (1 blank, 2 ink, 0 ignored). Sorted scores would destroy alignment. These are **evaluation only**. Code MIT; derived data CC BY-NC 4.0. See [LICENSE](../LICENSE). [Archie Fox](https://discord.com/channels/1079907749569237093/1583629269102497884/1584398500152610897) developed the fix. [Jamie](https://discord.com/channels/1079907749569237093/1583629269102497884/1584634804723515565) independently checked the earlier Mini result. Their tests were not this full-window study. [Upstream code using OneSheet](https://github.com/archie-fox/vesuvius-lite/blob/v0.6.0/vesuvius_lite/bench.py#L47-L58) · [Upstream comparison](https://github.com/archie-fox/vesuvius-lite/blob/v0.6.0/README.md#benchmarks-dynconv-int8--independent-community-replication).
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

![Matched-recall decisions on the same PHerc0841 chip](../results/portable.png)

Do **not** reuse the FP32 threshold blindly. On Intel the same FP32 cutoff gave DynConv 389 **more** true positives and 323 **more** false positives. On M2 those changes were +525 and +437. See the [full operating points](https://github.com/praysimanjuntak/onesheet/tree/v0.10.0/results/portable.csv). No inference here about Greek letters or the speed of an export. Vesuvius Challenge CT and annotations; ScrollPrize model; exports and DynConv fix by archie-fox. Code MIT, derived data CC BY-NC 4.0, full credits in [LICENSE](../LICENSE).

## Cross-host replay

[Portable](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-portable.zip) contains the chip kit plus both hosts’ raw probability maps for all eight Mini crops and the four-code experiment. For CPU-only offline replay in `onesheet-portable`:

~~~bash
shasum -a 256 -c SHA256SUMS
uv run --no-project --with numpy python portable_score.py
uv run --no-project --with numpy python portable_swap.py score
~~~

[Plan](https://github.com/praysimanjuntak/onesheet/blob/5af6801a1903e953c1221e471b0f18f7cffb9988/portability_protocol.json) · [All measurements](../results/portable.csv) · [Checksums of input bytes and graphs](../results/portable-inputs.json). Both hosts used ONNX Runtime 1.32.0, CPU only, two threads and batch 1. Mean absolute cross-host probability difference on labeled pixels, averaged over 40 maps: **0.000000059 FP32, 0.00598 static, 0.00201 DynConv**. Also included: 7-bit exports for two models and a static no-optimization control for `ink_9um`. Neither host tests pre-VNNI x86 hardware.

**What changed on the stress chip?** An exploratory test, not part of the full-window decision. With graph optimization disabled, just **4 of 2,097,152** codes differed at the first quantizer. Each differed by one. On both CPUs, giving the remaining graph the Intel codes produced 10,589 FP; giving it the Apple codes produced 12,113. Each original host's unchanged codes exactly reproduced its local logits. For the two observed vectors, maximum logit disagreement between hosts was 1.2e−6. Mixing codes produced host differences of up to 676 FP. This does **not** establish why switching on optimization changes results.

To test the same 16 combinations on **one** CPU, download [the old static graph](https://huggingface.co/archie-fox/vesuvius-lite-onnx/resolve/1539a2f1ebe7d7a277e7c55a93c06a648fa9e398/ink_9um_int8_qdq.onnx) as `ink_9um_int8_qdq.onnx` in the extracted directory. The script checks its SHA-256 before loading it. No PyTorch or second computer needed:

~~~bash
uv run --no-project --with numpy --with onnx==1.24.0 --with onnxruntime==1.32.0 python portable_swap.py local --model ink_9um_int8_qdq.onnx
~~~

Mask 0 uses Intel codes, mask 15 Apple codes. Bit 0 flips the first differing site in row-major order. The **injected** Intel range was 10,416–13,272 FP, not a range of naturally observed deployments. [All 16 combinations](../results/portable-swap.json) · [224 quantizers](../results/portable-trace.json).

**Were these four locations special?** On Intel with optimization off, perturb four activations just before quantization by one static step each, preserving the signs. Over 32 random sets of locations, the median absolute change at 25,556 TP was **1,221 FP static / 212.5 DynConv / 1 FP32**. Restricting the sites to the four affected channels gave 1,418 / 187 / 0.5. At the observed positions the pre-rounding perturbation changed the static count by 1,069, not the 1,524 from directly replacing the four integer codes. These are [seeded sensitivity checks](../results/portable-noise.json) on one extreme crop, not an estimate over scrolls.
In those 32 global draws, FP counts ranged from **10,529 to 13,680** for static, **7,787 to 8,586** for DynConv and **8,096 to 8,099** for FP32. Every static draw exceeded the largest DynConv count. DynConv is still sensitive: its slightly lower natural FP counts on this chip do not establish an improvement over FP32.
## Shift training and evaluation

**Keep stock Argus V3.** [Shift](https://github.com/praysimanjuntak/onesheet/releases/download/v0.10.0/onesheet-shift.zip) includes the 33-parameter ink heads, per-crop training statistics, all 56 evaluation score vectors and their references. [Protocol](https://github.com/praysimanjuntak/onesheet/blob/2d33d6d232ba4fb14b7f63f0667c3b2a9b522141/shift_protocol.json) · [Results](../results/shift.json) · [Every view](../results/shift.csv).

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

Do not train on the evaluation maps. Code MIT; derived data and fitted heads CC BY-NC 4.0. See [LICENSE](../LICENSE).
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

For Fusion only, also place the [Halo](training.md#halo-training-data) shards in `data/halo/` and the original and extra [Rescue](training.md#onesheet-rescue) training shards in `data/rescue/train/`. Run `cpu fusion_data.py "$model"` once per model, then `cpu fusion_data.py pack`, `cpu fusion.py fit`, `cpu fusion_score.py`. For the separate Shift trial use Halo, Bench on the same filesystem, the Argus checkpoint in `models/` and the [Halo training setup](#refitting-halo). Run `cpu shift_trial.py check`, `cpu shift_trial.py run --device cuda`, then `cpu shift_score.py --collect` on a matching setup. The reference hashes intentionally reject a different stock map.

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

[Fixed protocol](https://github.com/praysimanjuntak/onesheet/blob/146c7491b629c426d04a22a018af8a5f1528ab08/bench_protocol.json) · [Every view](../results/bench-lite.json). These are our runs of [archie-fox's vesuvius-lite exports](https://huggingface.co/archie-fox/vesuvius-lite-onnx/tree/1539a2f1ebe7d7a277e7c55a93c06a648fa9e398), **not** an independent evaluation of OneSheet by the model authors. One CPU call per chip, 17 supplied layers, per-chip z-score, sigmoid, no direction search or antiflood. No claim of unseen data or of quantization loss. Model-specific orientation and preprocessing can matter. Average views within each scroll, then weight scrolls equally.

![Every Mini chip and model, scores stretched for display only](../results/bench-mini.png)

Optional: rerun inference in a disposable copy with `uv run --no-project --with numpy==2.5.4 --with onnxruntime==1.32.0 python bench_lite.py`. This downloads five checksum-pinned ONNX exports unless present under `models/`, and replaces the score maps and JSON. Runtime and hardware can change scores slightly. Source credits: Vesuvius Challenge, Youssef Nader, Vincent Lemonnier and contributors, ruiconte, Domenico Russo, ScrollPrize and archie-fox. See [LICENSE](../LICENSE) for MIT code and CC BY-NC 4.0 data and scores.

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

[All 40 paired scores, correlations and errors](../results/bench-precision.json) · [All images with shared contrast within pairs](../results/bench-precision.png). INT8 AP decreased on 25 of 40 pairs. This is a deliberately class-enriched diagnostic, not an estimate of average deployment loss. The comparison changes both precision and runtime. It measures agreement with annotations, not the legibility of Greek text.

**Where correlation misleads.** The largest AP loss was `ink_9um`, PHerc0841 `20260220213127`, native top left (2944, 2752). I selected it after scoring and exported an additional FP32 ONNX control. In the same CPU runtime, FP32 AP was 0.85827 vs INT8 0.81983. At 25,556 of 31,945 ink pixels found, FP32 marked 8,097 background pixels as ink and INT8 marked 12,101 of 33,591. This uses raw, unrounded probabilities and a per-map 80% recall threshold. Both FP32 implementations gave the same counts. It is a reproducible stress case, not a claim that all INT8 models fail. [Thresholds and third control](../results/bench-onnx.json).

![Same-runtime false positives, including added and removed calls](../results/bench-errors.png)

Optional inference in a fresh copy: place the [pinned model definition](https://raw.githubusercontent.com/archie-fox/vesuvius-lite/f4555af7ad69f00878cbf3ec375d2c2b246b8453/vesuvius_lite/model.py) at `lite_model.py`. Download the five `checkpoints` URLs from `bench_precision_protocol.json` and the five `<name>_int8_qdq.onnx` exports from the pinned Hugging Face revision into `models/`, keeping each basename. Both `ink_9um` seeds are named `step-075000.pth`; only **seed 42** matched all three unquantized 3D convolution tensors in the export. We verify checksums and strict state dictionaries and never load unrestricted pickle. `bench_precision.py --infer` requires CPU PyTorch; `bench_onnx.py --export` also requires ONNX and ONNX Runtime. Original runs: PyTorch 2.15.0, ONNX 1.24.0, ONNX Runtime 1.32.0, NumPy 2.5.4. The FP32 export uses the same legacy opset-18 exporter as Lite. No weights bundled. See [LICENSE](../LICENSE) for the authors and data terms.

## Bench full

[Download the full evaluation kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.9.0/onesheet-bench.zip). Eight 17-plane native CT windows, their registered reference masks, tile coordinates, stock Reader V3 and Argus V3 predictions. **Evaluation only.** No private material, whole volumes, external weights or GPU needed for scoring. These previously studied public references are not a blind or official prize test.

```bash
cd onesheet-bench
shasum -a 256 -c SHA256SUMS
uv run --no-project --with numpy python bench.py data/bench/stock
uv run --no-project --with numpy python bench.py data/bench/argus
```

For your own reader, input `data/bench/ct/<sid>.npy` as `uint8 [17,H,W]` without reversing it. `data/bench/cases.json` gives shape, native row/column origin, provenance and local `[y,x]` inference tiles. Predict **one map at the original H×W** for each of the eight IDs. **Don't cut scores off at 0 before you save them.** The script keeps equal scores together, so all points cut to 0 count as one group. Lucas lost 6 points on one view that way (45.0% instead of 39.2%). Save `my_maps/<sid>.npy` with finite probabilities in [0,1] or uint8/uint16 scores, higher meaning ink. No padding or abstention on labeled pixels. Use `uv run --no-project --with numpy python bench.py my_maps`. For grayscale PNG use `--with pillow` too. Labels in `data/bench/labels` are 0 ignored, 1 blank and 2 ink.

| Full-window baseline | AP | ROC AUC | Blank FPR at ≥80% recall |
|---|---:|---:|---:|
| [Reader V3](../results/bench-stock.json) | 0.77082 | 0.88566 | 19.99% |
| [Argus V3](../results/bench-argus.json) | 0.78347 | 0.89570 | 17.16% |

15,679,236 supervised positions including 3,699,981 ink. Some views overlap. The scorer scales uint8 by 257, rounds probabilities to uint16, keeps ties intact and uses every nonzero reference position. It averages views within each object and gives each object equal weight. Per-view recall thresholds describe the curve; they are not a deployable threshold. Both baselines used 384px tiles, 192 stride with edge alignment, floored Hann blending and no test-time augmentation. The footprint and prevalence differ from Mini. Do not compare their AP values directly.

References: Vesuvius Challenge PHerc0841 20260918 supervision ∩ validation on three registered meshes, [Youssef Nader's PHerc1447](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317) w058/w060 refined masks, and [Vincent Lemonnier and contributors](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels/tree/e5db4e3708dcc9d2377953e48ec13173981775a6) `role=reference` PHerc0306B retracings and PHerc0846B hand strokes with valid geometry. Layers: 0841 6–22, 1447 20 down to 4, 0306B 2–18, 0846B −8 to +8 along normals. Some sources use model assistance; upstream reader exposure is unknown. Stock predictions credit Domenico Russo and ruiconte. See [LICENSE](../LICENSE) for MIT code and CC BY-NC 4.0 data and scores.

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

[Every view and seed](../results/halo.csv) · [Decisions, FPR and AUC](../results/halo.json) · [Training traces](../results/halo-fit.json). To merge one experimental adapter with [stock Reader V3](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46), use `uv run --no-project --with numpy --with torch python v3_reader.py --base reader-v3.pth merge data/halo/adapters/384_opposing_fine-42.pt merged.pth`. See the [source checkout](https://github.com/praysimanjuntak/onesheet/tree/v0.9.0#refitting-halo) to repeat training. Credits in [LICENSE](../LICENSE); code MIT, derived data and adapters CC BY-NC 4.0.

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

## Reader V3 paired transfer

**Does the V4 filter help a real CT reader?** In a [fixed, single-seed trial](https://github.com/praysimanjuntak/onesheet/blob/12a0dce32a3fc42489c73339ea1dc6eeedbe8d9b/rescue_v3_protocol.json), the filtered labels beat the matched uncertainty control on AP in all five initial views. But **stock Reader V3 was better on both scrolls**. Treat the adapters as experimental controls, not replacements.

We fine-tuned two copies of [Domenico Russo's Reader V3](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) on the 1,187 PHerc0814 CT crops. Same frozen encoder, initial decoder, order, transforms and class budgets. The only difference was which V4 calls were ignored. One pass at 128², seed 42, batch four (last batch three), 297 updates. Inference used CT alone at 384², stride 192, Hann blending. Every stock score map matched the earlier release byte for byte. The trial does not isolate the effect of using 128² instead of 384² for training.

| Object | Stock AP | Drop uncertain V4 | Drop opposed V4 | Stock + difference |
|---|---:|---:|---:|---:|
| 0841 · initial | 0.75302 | 0.74534 | 0.74718 | 0.75380 |
| 1447 · initial | 0.67088 | 0.65975 | 0.66149 | 0.67073 |
| 0306B · separate | 0.89958 | 0.90079 | 0.90070 | 0.89930 |
| 0846B · separate | 0.75980 | 0.72922 | 0.73421 | 0.76372 |

Initial five views: 10,956,211 annotated pixels, AP weighted equally by scroll **0.70255 → 0.70433** versus **0.71195** stock. Blank false positives at ≥80% ink recall: 31.35% → 31.23% versus 29.57% stock. Some 0841 views overlap. Two of the five within-view intervals for the filtered-minus-control AP difference include zero. These are small effects from one run, not independent replications by five teams. [All scores](../results/rescue-v3.csv) · [Decision and 512px paired intervals](../results/rescue-v3.json) · [Fit trace](../results/rescue-v3-fit.json).

![The five initial views, identical displays within a row](../results/rescue-v3.png)

### Can the shared update be removed?

After seeing the initial results, we [fixed a separate test](https://github.com/praysimanjuntak/onesheet/blob/98d87161c28d3b3d4481476fc6585b3c9da78feb/rescue_delta_protocol.json). Apply `stock + (opposing_fine − uncertain)` to decoder and ink-head parameters only. No additional fitting, scale search, prediction blending or extra inference cost. This tests a hypothesis, not a way to change the first trial's outcome.

On the 4,723,025 annotated positions on PHerc0306B and PHerc0846B, equal-object AP was 0.83151 vs 0.82969 stock. The difference did **not** pass the requirement to beat stock on both objects. PHerc0846B gained 0.00392 AP (paired 512px interval +0.00133 to +0.00677), but PHerc0306B lost 0.00028. One 0306B crop fits inside a single 512px block, so we give no resampling interval for it. Across both studies the filtered fine-tune beat the uncertainty fine-tune in seven of eight views; it lost on `ec_11_994172024_19_22`. [All eight views](../results/rescue-delta.csv) · [Intervals and matched false-positive counts](../results/rescue-delta.json).

![Separate 0306B and 0846B test views](../results/rescue-delta.png)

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

The paired run used Python 3.14.8, PyTorch 2.15.0+cu132 and NumPy 2.5.4. The code defaults to CUDA; use `--device cpu` on either reader script for full precision. `rescue_delta.py build` reconstructs the third adapter from the original pair and stock. Scoring requires the same stock and matched maps for the diagnostic views across both inference passes. Predictions can vary across software and hardware. Code MIT; derived labels, scores, images and adapters CC BY-NC 4.0. See LICENSE.
