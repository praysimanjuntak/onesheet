# Unwrapping: checks, crops and spiral speed

## A spiral fit without checked patches

**In short:** two commands give a spiral fit its patches, and nobody has to check them. The surface tracks they need exist for 26 scrolls, nine of the 13 prize scrolls among them. In PHercParis4, the one scroll where both kinds exist, fits from grown patches that were checked and linked score 65.7%, 79.7% and 78.0% on points that people had marked and no fit saw. With the patches people checked it is 55.5%, 73.9% and 74.8%. Grown patches alone do not get there (56.8%, 70.5% and 70.2%). What makes the difference is that the fitter learns how many windings lie between the patches. Checked patches gain from that too, and then both are level: 66.7%, 77.6% and 79.9%. **Those grown patches began at random starts. The released `grow_patches.py` picks its starts by another rule, and its patches [have not been fitted in PHercParis4 yet](#evidence-from-fits).**

### Two commands

~~~bash
SRC=https://raw.githubusercontent.com/praysimanjuntak/onesheet/v0.22.1/src/winding
uv run $SRC/grow_patches.py PHerc0139 5000 6000 out --count 10000
uv run $SRC/link_windings.py out
~~~

You only need [uv](https://docs.astral.sh/uv/). No graphics card, nothing to clone. The second command stops if `out/linked` is already there, so move it away before you run it again. Runs documented here: PHercParis4, PHerc0009B, 0139, 0306B, 0332, 0343, 0343P, 0500P2, 0814, 0841 and 0846A.

**`grow_patches.py`** fetches the team's surface tracks for your slices, and grows patches from them with [Villa's own grower](https://github.com/ScrollPrize/villa/blob/5a4388f08cc547e6a1a037f949173e731a3e7aa2/spiral-fitting/grow_track_graph.py).

- **Scroll and slices.** Any scroll in the team's [spiral datasets](https://dl.ash2txt.org/datasets/spiral_datasets/). If it has two scans, name one: `PHerc0841/20260319124803`. A local copy works too: give its path up to `.vctracks`.
- **How many?** The tested sets had 13,601, 25,869 and 20,707 patches in 1,000 slices each. The same command again adds more, always from new starting points. 10,000 took 54 minutes with 16 workers on a server. Two workers make about 27 a minute, that is six hours. 3,000 took 56 minutes on a MacBook with an M2 and 8 GB. Fetching the tracks comes on top, 16 minutes on a slow line, and says little meanwhile.
- **You get** `out/patches`, tifxyz folders for VC3D or for the fitter.
- **The voxels are those of the scan the tracks were made from.** The tool prints its name. If that says `L2`, they are voxels of level 2, a quarter of the full size in each direction. Since December some scans exist in a second reconstruction, shifted by a few dozen slices. These patches do not fit it.
- **Take 900 slices or more.** The tool uses only tracks that lie wholly between your slices, and in a low window the tall ones are missing. For 30 patches of PHerc0332 it had to throw away 23 starts in 1,000 slices, 42 in 700, 205 in 500 and over 740 in 400. In 300 slices none of 2,581 starts gave a patch of 0.1 cm².

**`link_windings.py`** counts the windings of the scroll, and holds every patch against that count. The counting is [Matt Watts' lattice-unroll](https://github.com/mrwatts88/lattice-unroll), which gives every surface track a whole winding number. He made it to unroll a scroll without any fit, and it also writes one surface per winding, in `out/windings`.

- **It finds patches that jump.** If fewer than 95% of a patch's vertices agree on one winding, the patch probably lies on two sheets and is left out. Nobody has to know the truth for that. `out/linked/patches.csv` lists the share for every patch, `--agree` moves the line. The column `seen` says how many vertices had a track nearby. Under 30 the patch is left out too, because then the count cannot tell.
- **`--cut` saves what is good in a patch that jumps.** It cuts out 40 voxels around the place where the winding changes and keeps every piece that lies on one winding. Use it for long traces and for the team's fibre strips, [there it is worth 11.8 points](#against-the-teams-own-fibre-strips). The patches of the first command hardly need it, 97% of their area passes anyway.
- **`--windings` takes finished windings instead of a count,** for example from [sheetwalk](https://github.com/musicowololo-source/sheetwalk): `link_windings.py out --windings FOLDER --axis umbilicus.json --z 9900 10900`. `FOLDER` holds one tifxyz per turn, `w001` innermost, each grid one whole turn wide. [What that changes](#finished-windings-instead-of-a-count)
- **It tells the fitter how many windings lie between the rest.** 30,000 rays go outward from the middle of the scroll. The patches a ray meets become one relative-winding collection in `out/linked/drawn_control_points.json`.
- **It does not notice when two neighbouring sheets carry the same number.** Then the steps across that place are one too small. In PHercParis4 near z 8000 samvsn found such a place, and [nearly the whole loss of his first fits there](https://github.com/samvsnvsn/sheetvote/blob/main/docs/SPIRAL.md) came from it. By [sheetwalk](https://github.com/musicowololo-source/sheetwalk)'s windings, 21% of the winding steps I give the fitter are wrong in each of my three regions: 32 to 34% where a ray meets two patches with the same number, 15 to 16% elsewhere. Leaving out the steps across such places would remove about half of the wrong ones and a quarter of the right ones. I tell them all, because I find no loss in the fits: with sheetwalk's numbers in place of mine they [score the same](#finished-windings-instead-of-a-count), and near z 8000 99% of my points on arcs are right.
- **It needs dense tracks.** In PHerc0343P it could number only 55% of the track points, in the other scrolls I tried 95% to 99%. The tool prints this share. The tracks do not reach every height either: in PHerc0139 they begin at z 4500. The tools say so and use what is there.
- **Memory and time** depend on the scroll. Both commands together, 1,000 slices and 5,000 patches, took 23.5 minutes in PHerc0814, 29 in PHerc0841, 39 in PHerc0306B, 41 in PHerc0846A and 43 in PHerc0343, on an Intel i7-14700 with 12 workers and at most 5 to 14 GB. The counting alone took 3 GB and 3 minutes (PHerc0332), 5 GB and 6 minutes (PHerc0814) or 13 GB and 22 minutes (PHerc0343). A MacBook with an M2 and 8 GB needed 14 minutes for PHerc0332. 1,000 slices of PHerc0139 took 28 minutes and 8.5 GB on a laptop, seven of them in silence while it looks for the middle. 1,900 slices took 23 GB and 54 minutes, so stay near 1,000.
- **`--axis umbilicus.json`** if your scroll has one in the voxels of the tracks. Otherwise lattice-unroll looks for the middle itself. On PHerc0139 that is as good as a hand-placed one: both times 33 of 36 neighbouring published windings come out exactly one apart. **On PHerc0813 and PHerc0826 it is not.** There it [lands beside the middle](https://github.com/samvsnvsn/sheetvote/blob/main/docs/BENCHMARK.md#patches-for-prize-scrolls-next-to-onesheet-and-sheetstack), in PHerc0813 [by 500 to 900 voxels](https://github.com/samvsnvsn/sheetvote/blob/main/docs/SPIRAL_PLAN.md), and cannot tell which way the scroll winds. samvsn found this. In a later run over z 8000 to 8900 of PHerc0813 it was 480 to 1,330 voxels off, and of the winding steps counted about that line only 42% were right. So give it an umbilicus wherever there is one.
- **How to see that the middle was missed.** `out/axis.json` holds the radius of the innermost sheet that goes all the way round. Where the middle was found it is 40 to 215 voxels, where it was missed up to 1,640. Since v0.22.1 the tool names the heights where it is over 300, or says that it found only one point. That happened in three of the nine sets in [v0.20.0](https://github.com/praysimanjuntak/onesheet/releases/tag/v0.20.0): PHerc0846A (9 of 15 heights), PHerc0009B and PHerc0500P2 (one point each). No middle line is published for these three, so I cannot say how many of their winding steps are wrong. Take their patches, but count again with a line of your own.
- **A second run** keeps the count of the first, with its middle line and direction. For another line, delete `out/windings`. Up to v0.22.0 the tool ignored `--axis` and `--sense` then, without a word. And it stops if the line runs beside the sheets, because then it is in other voxels. The lines in the open data bucket are often in full-size voxels, those beside the tracks fit.
- **It finds out which way the scroll winds,** by counting 200 slices both ways. The wrong way breaks more of lattice-unroll's votes: in PHerc0332 90.9% of them fit one way and 87.9% the other. This matters. Counted the wrong way, only 47% of the steps between two sheets on a ray come out the same there. I tried ten scrolls. In six the two ways differ, and it picked the known direction each time. In the other four hardly a track goes all the way round. Both ways fit alike there and give the same steps (97% to 100% of them). `--sense` sets it by hand: Villa's `spiral_outward_sense` `CW` is 1, `ACW` is -1.

**For the fitter:** use `out/linked/patches` as `verified_patches` and put `drawn_control_points.json` beside it. Then change two settings, in VC3D's advanced config or in `FIT_SPIRAL_CONFIG_OVERRIDES`:

~~~json
{"sample_count_relative_winding_pcls": 500, "loss_weight_unattached_pcl_dt": 0}
~~~

With Villa's default of 48 the fitter would draw only 5 rays per step in 1,000 slices, now it draws 53. The second keeps it from pulling points that lie on no patch to whichever winding is nearest. My fits also ran without fibres and gradient magnitude, which are on by default. For the same, add `"input_use_fibers": false` and `"input_use_gradient_magnitude": false`. You still need the umbilicus, the outer shell and the surface normals. [Villa's README](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting#readme) says where they go.

### Does it find real text?

PHerc. 139 is Philodemus, *On Gods*, Book 8. The team [read that title](https://arxiv.org/abs/2606.29085) on a surface people had traced. I ran the two commands over the same part of the scroll (z 9000 to 10900), fitted a spiral, and gave both surfaces to Domenico Russo's [Reader V5](https://github.com/DomRusso2/reader-v5). I had [fixed the rules](../src/winding/plans/title-test.md) before I looked at anything there.

![The title of PHerc. 139 twice, read by the same reader. On the surface traced by people and on the one from the spiral fit stands the same line of large letters](../results/title.jpg)

*Περὶ θεῶν, η: On Gods, 8. Above the traced surface, below the mesh of the spiral fit, flattened the way Villa's grower does it. Same scan (9.4 µm), same reader, same scale. I used the traced surface only to know where to cut.*

- **One sheet.** 93.9% of the traced surface lies on a single winding of the fit (my mark was 90%). In the median the two surfaces are 12 µm apart. The next winding is 0.18 mm away.
- **The same sheet on the ink maps.** I moved every point of the traced surface onto the fit's winding, so that both maps [lie on the same grid](../results/title-grid.jpg). Where both have a value, on 89% of the pixels, they correlate at 0.95 (my mark was 0.5). On the windings next to it, it is 0.17 and 0.06. **That number says nothing about the letters:** read from the wrong side, where no title is to be seen, the two maps correlate at 0.90 and 0.92 as well.
- **No hand in it.** The first fit still used the scroll's middle line, drawn by David Josey. So I ran [a second one](../src/winding/plans/title-no-line.md) with the line that `link_windings.py` finds by itself, 1.9 mm away from his in the median. It came out the same: 93.2% on one winding. The picture shows this one. What else the fit got: surface normals, made from the team's surface prediction, and the outline of the masked scan.
- **Without a fit it already holds.** The title goes round the scroll 2.3 times. Lattice-unroll's count keeps it on one winding all the way: 98.3% of the points that have a track nearby. The patches alone cover 81% of it.
- **What is weaker.** One letter at the top right is clear on the traced surface and faint on mine. The I of ΠΕΡΙ is broken where two windings of the mesh meet.
- **The picture is no test of reading.** Reader V5 has very probably learned from this very title. [Its page](https://github.com/DomRusso2/reader-v5#training-data) names the hand labels of PHerc0139 from [HercuLabels](https://github.com/Dreamskid/herculabels) and those of [vincentl065](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels) as training data, and both sets hold the title. Up to v0.22.0 this page said that it only knew other parts of the scroll. That was wrong.

[Numbers and fitter settings](../results/title.json) · Scripts: [check](../src/winding/title_check.py), [cut out](../src/winding/title_own.py), [flatten](../src/winding/title_flat.py), [compare](../src/winding/title_compare.py)

### How clean are the patches?

Two random points of a patch that lie on different sheets are a wrong pair. The check never sees the judge:

| | Judge | All patches | On one winding | Left out | Area kept |
|---|---|---:|---:|---:|---:|
| PHerc0139, z 4500–6000 | [AndreasHad's unrolling](https://github.com/AndreasHad04/pherc139-unrolled) | 5.1% | **2.6%** | 27.5% | 90% |
| PHerc0332, z 6000–7000 | the team's fit FR20 | 14.4% | **9.2%** | 27.9% | 72% |
| PHercParis4, z 9900–10900 | a fit with only checked patches | 3.3% | **2.9%** | 14.1% | 97% |
| PHercParis4, z 13400–14400 | the same | 1.7% | **1.4%** | 11.6% | 97% |
| PHercParis4, z 8000–9000 | the same | 1.5% | **1.1%** | 11.5% | 97% |

**The same on scrolls it had never seen.** Qual's [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) holds 14,678 traced patches in 28 scrolls. Where one of them follows a sheet, it shows whether a grown patch leaves that sheet. I set up this judge on PHerc0139, [fixed the rules](../src/winding/plans/atlas-check.md), and then ran it once over the other four scrolls whose tracks lie in the same scan:

| | All patches | On one winding | Left out |
|---|---:|---:|---:|
| PHerc0139, to set it up | 2.3% | 1.6% | 12.5% |
| PHerc0814 | 5.2% | **3.5%** | 12.2% |
| PHerc0841 | 6.1% | **3.7%** | 9.0% |
| PHerc0306B | 3.6% | **2.6%** | 11.5% |
| PHerc0846A | 4.8% | **3.9%** | 16.5% |
| PHerc0343, only 9 ATLAS patches | 3.1% | 1.9% | 10.4% |

**One of my two claims failed.** I had claimed that in every one of the four the patches left out have at least three times the share of wrong pairs of those kept. That is true in three (3.5, 4.4 and 4.2 times). In PHerc0841 it is only 2.4 times. The other claim holds: with every scroll counting the same, the patches it keeps have 1.5 points fewer wrong pairs than all of them (95% interval 0.9 to 2.1). An ATLAS patch is only 4 mm wide, so this judge sees fewer jumps than the ones above. [Every number with its interval](../results/patch-check.json)

- **PHerc0139:** judged by version 1.1 of AndreasHad's unrolling, for which he counted the whole scroll again. The tenth of it where he doubts the number himself is left out. By his version 1.0 it was 4.6%, 2.3% and 24.4%. The [rule](../src/winding/plans/version-1-1.md) was fixed before I had his new turns.
- **PHerc0332:** the team's own held-back grown patches have 12.6% by the same fit. FR20 is the weaker judge of the two: it also misses a quarter of the area of those patches.
- **PHercParis4 is cleaner from the start,** because its tracks come from a 2.4 µm scan. For comparison: in the patches people checked 0.8% of the pairs are wrong by the same kind of fit, in the unchecked auto-grown traces 16% to 19%.
- **The start matters.** Patches from long tracks are cleaner. But the longest tracks lie side by side, so the tool starts from the longest one in every cube of 150 voxels, then from the second longest, and so on. In PHerc0139 10,000 patches started this way have 4.6% wrong pairs (95% interval 4.4 to 4.8). From random ones of the longest tenth it was 6.1% (5.8 to 6.4). They cover the same papyrus: 293 against 299 cm². The fits in PHercParis4 below still used random starts.
- **Size matters more than area.** 7,787 patches of every size gave a fit of 43.7%. That is more than no patches (28.5%) but less than the unchecked auto-grown traces (46.7%), so my [first plan](../src/winding/plans/grown-first.md) failed on that question. 13,601 patches from 0.1 cm² gave 56.8%, although they cover hardly more papyrus: 193 cm² against 185, every place counted once. They lie up to 14 deep and hold each other.
- **OneSheet's cutter helps here too.** I ran the [released recipe](#cut-traces-for-a-spiral-fit), unchanged, over 9,142 grown patches of PHerc0139, with the name of their scan added to `meta.json`. `grow_patches.py` writes that name since v0.22.1. Wrong pairs fell from 5.5% to 4.1%, and 98% of the area stayed.
- **On somebody else's surfaces.** AnonymousCat, who makes [Papyrus Ridge](https://github.com/waleed2247/papyrus-ridge-tracer), ran [OneSheet's cutter over 28 extensions](https://github.com/waleed2247/papyrus-ridge-tracer/blob/fa1d1a954d4096ed21ee94a3ba4235d3449054cd/continuation/ONESHEET.md) that his own tracker had grown on PHerc0139. By Mihajlo Nestorović's [benchmark](https://github.com/nestorvfx/RectoLocalScrollSolvers) 20 of them fail. The cutter stopped 18 of these and passed two that drift off slowly, without a step. I [fixed three claims](../src/winding/plans/extensions.md), rebuilt his 28 surfaces with his code, and held them against the count:

| | Failed ones stopped | Good ones stopped |
|---|---:|---:|
| The [cutter](#cut-traces-for-a-spiral-fit), by his test | 18 of 20 | 3 of 8 |
| `link_windings.py` | 16 of 20 | 1 of 8 |
| Either of them | **20 of 20** | 4 of 8 |

  Both slow climbs are left out by the count. But only one of them was really seen (89.5% of it agree). The other lies below z 4500, where this scroll has no tracks, and the tool leaves out what it cannot judge. His warning is the one to remember: a patch that the cutter keeps whole can still be wrong. My claim that the count alone does as well as the cutter failed. And his own remark holds here too: long extensions fail more often, so length alone would sort these 28 well. [Every case](../results/extension-check.json)

  **Then he made it harder, and two of my [three claims](../src/winding/plans/extensions-changed.md) failed.** He tracked 13 of the cases again with other settings. By the same benchmark 19 of the 39 changed surfaces fail:

| 39 changed surfaces | Failed ones stopped | Good ones stopped |
|---|---:|---:|
| The cutter, by his test | 9 of 19 | 3 of 20 |
| `link_windings.py` | 8 of 19 | 5 of 20 |
| Either of them | **12 of 19** | 8 of 20 |

  I had claimed at least 16 together, and at least 10 for the count. Seven failures pass both checks. In four of them every vertex that found a track agrees, but only about a third found one, against half or more in the good ones that have tracks at all. Where a surface leaves its sheet there is no track under it, and the check says nothing. So look at `seen` in `patches.csv` before you trust a patch from another tool. [His test](https://github.com/waleed2247/papyrus-ridge-tracer/tree/main/continuation/fibers/coverage/rescue) · [Every surface](../results/extension-changed.csv)

  **What would have caught them is his idea:** look only at the part that was newly grown, and ask how many of its vertices have a track nearby. With fewer than half, that alone stops 17 of the 19 failed surfaces and 3 of the 20 good ones, and in the 13 originals 5 of 5 and 3 of 8. He had named this measure [before he saw the votes](https://github.com/waleed2247/papyrus-ridge-tracer/blob/c974ee78c59a58b81983e5384a1b667e97b19fb0/continuation/fibers/coverage/rescue/TRACKS.md#map-track-support), but we both knew by then which surfaces fail. So it still needs a test on new ones. [Every vote](../results/extension-changed/track_votes.csv) · [By region](../results/extension-changed/regions.csv)
- **A judge I gave up.** On one more scroll I first tried the whole-scroll surface of Adam Betka's [HerculeX](https://huggingface.co/datasets/broekzak/herculex_sheets). It put 57% of the pairs on different sheets in the patches left out, but also 46% in those kept. Its own page says that it jumps where its pieces join, so it cannot judge patches this small.
- **They stay small.** Of hundreds of starts in each of four other scrolls none gave more than 1.3 cm², whatever `--max-size` says. The tracks end there.

### Do the winding numbers agree with people?

The team's annotators traced fibres by hand in [PHerc0332](https://dl.ash2txt.org/other/annotators/0332_fibers/) and [PHerc0139](https://dl.ash2txt.org/other/annotators/0139_fibers/). A horizontal fibre stays on one sheet. So after a full turn along it, our winding number has to be one higher.

![Left a cut through PHerc0332 with a fibre that goes round almost nine times, coloured by our winding number. Right the number climbs one step with every turn, there and in PHerc0139](../results/fibres.png)

Take two patches that touch the same fibre. Are their numbers as many apart as the fibre makes turns between them?

| Right pairs, with the 95% interval | PHerc0332, z 6000–7000 | PHerc0139, z 4500–6000 |
|---|---:|---:|
| **Both pass the check** | **92.8% (73 to 97)** | **97.0% (88 to 99)** |
| The same, about one turn apart | 96.5% (88 to 98) | 98.4% (90 to 100) |
| One or both left out by the check | 69.6% (53 to 81) | 77.9% (56 to 87) |

- **No fibre went into growing, counting or checking.** [All three claims](../src/winding/plans/fibres.md), fixed before the test, held: at least 90% right pairs in PHerc0139, the same one turn apart, and fewer right ones with a patch that the check leaves out, in both scrolls.
- **Few fibres go all the way round,** 7 and 5. The long ones meet the most patches, so they hold most of the 73,674 and 48,060 pairs. That is why the intervals are wide. The mean of the fibres is lower, 77% and 78%.
- **It is not perfect.** In the picture the last half turn is one too low.
- **Only horizontal fibres count here.** Vertical ones lie on the other side of the sheet, closer to the next one. In a first look at PHerc0332 they did worse, so I left them out before I looked at anything else.

**Next to the team's best fit.** The team fits PHerc0332 itself. To score its fits it holds back [51 hand-traced lines](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/slice_lines/), each on one sheet for about three turns, and 22 hand-traced fibres. Its fit FR20 learned from the rest of its 303 hand-traced fibres. The count gets surface tracks and nothing else, and needs no graphics card. By the team's rule a point is right if it lies less than half a winding from the median of its line:

| Points on the right winding | The count alone | FR20, the same points | FR20, all points |
|---|---:|---:|---:|
| The 51 lines | 85.5% (81 to 89) | **90.7% (89 to 92)** | 88.0% |
| Fibres that go round | 78.9% (69 to 90) | **94.4% (92 to 97)** | 92.3% |
| Fibres that run upwards | 85.6% (78 to 93) | 88.3% (82 to 94) | 86.1% |

- **On this scroll the team's fit counts better,** on the lines by 5.2 points (95% interval 2.5 to 8.1). Until now this page said that I could not tell which of the two is right.
- **Where the count slips.** Between z 3190 and 3480 it has one winding too many in a part of the scroll, and only half of the points on some lines there are right. Counted in a window that starts 1,000 slices lower, most of the same places come out right.
- **The count has holes.** Only 47% of the points on the lines have a numbered track within 4 voxels. The fit has an answer everywhere.
- **The check still finds bad patches.** The team also scores its fits on 597 grown patches that it holds back. Our check passes 478 of them, flags 118, and finds too few tracks for 1. FR20 fits 77.4% of the area of those that pass and 64.8% of the flagged ones. So some of what looks like the fit's mistakes are the patches' own. [The list](../results/count-lines-patches.csv)
- **One of my three claims failed.** I had said 85% or more on the fibres that go round, and the mean of them is 82%. The other two held, 85% or more on the lines and the difference between the patches. The [plan](../src/winding/plans/count-lines.md) was public before the count was finished. [Every line](../results/count-lines.json)

### Check the traces you already have

The same count works on traces that another tool made. Fetch the tracks without growing anything, then point the check at your folder:

~~~bash
uv run $SRC/grow_patches.py PHercParis4 13400 14400 out --count 0
uv run $SRC/link_windings.py out --patches unverified_patches
~~~

Any folder of tifxyz traces will do, if they are in the voxels of the tracks. What a `mask.tif` takes out does not count (since v0.22.1). A trace that goes round the scroll more than once never passes as a whole, however good it is. With `--cut` it stays, in pieces. `out/linked/patches.csv` has a line for each: `agree`, the share that lies on one winding, `seen`, how many vertices had a track nearby, and `vertices`, how many there are in your slices.

![Percent of wrong pairs in the unchecked traces: all of them, those the count passes, those the cutter keeps, and those that pass both](../results/traces-count.png)

I tried it on the unchecked auto-grown traces of PHercParis4. The judge is a spiral fit from checked patches that never saw them:

| Wrong pairs | z 9900–10900 | z 13400–14400 | z 8000–9000 |
|---|---:|---:|---:|
| All unchecked traces | 30.8% | 16.0% | 19.3% |
| They pass the count | 18.1% | 5.5% | 6.4% |
| They do not | 36.9% | 25.5% | 24.6% |
| [Healthy](#which-unchecked-traces-are-healthy) by the cutter | 15.1% | 5.8% | 6.0% |
| **Healthy, and they pass the count** | **12.1%** | **3.7%** | **3.2%** |

- **It makes no use of the truth, and what passes is much cleaner.** But it is strict: 30%, 43% and 29% of the area pass. A trace that fails may only lie where the tracks are thin.
- **Alone it ranks about as well as the cutter.** AUC for traces with more than 5% wrong pairs: 0.80, 0.84 and 0.79 against 0.79, 0.81 and 0.80. They see different things, the cutter another scan and the count the windings around, so use both. `trace-health.csv` has the health of all 40,782.
- **Look at `seen` as well.** Among the traces that pass, those with a track under at least 70% of their vertices have 3.4% and 4.8% wrong pairs in the last two regions, the others 8.2% and 7.7%. Fewer than half usually means that the count could not judge the trace.
- **More tracks help.** With denser ones, which I extracted myself, 38%, 50% and 40% of the area pass, and the AUC rises to 0.85, 0.87 and 0.85. The [plan with its three claims](../src/winding/plans/traces-count.md) was written for those. They all held. With the public tracks one of them fails in the last region: there the count alone does not rank better than the cutter. Numbers for [public](../results/traces-count-public.json) and [denser](../results/traces-count.json) tracks
- **A small trace can still drift off unseen,** as the 39 changed surfaces above show. And a region of PHercParis4 takes half an hour on a desktop computer.

### Evidence from fits

**The score.** People marked points on the sheets, and no fit saw them. A point counts if the fit has it within 0.45 of a winding of the right one, and the sheet passes within 6 voxels (58 µm). That is Villa's own rule. The number is the mean of three kinds of marks: arcs within a slice, fibres that run up the scroll, and marks that count windings. Fibres are over 90% of the points, so without this mean the table would look different: of all points together the linked patches have 40.5%, 54.2% and 49.5%, checked patches 33.0%, 45.8% and 50.8%, and the team's [fibre strips](#against-the-teams-own-fibre-strips) 48.8%, 54.9% and 57.2%.

**Which patches these are.** "Linked patches" are grown patches that `link_windings.py` checked and linked. They were grown with Villa's grower from [40,000 random starts](../src/winding/plans/no-human.md) per region, among the longest tenth of the tracks, and 10,000 from an earlier set. That was before `grow_patches.py` existed. The command starts from the longest 5% of the tracks instead, the longest in every cube of 150 voxels first. Its own patches have been fitted at the [title of PHerc. 139](#does-it-find-real-text), and in PHerc0332 on another track file. In PHercParis4 they have not been fitted yet.

| Score | z 9900–10900 | z 13400–14400 | z 8000–9000 |
|---|---:|---:|---:|
| No patches, only the team's winding inference and normals | 28.5% (3 fits) | 29.2% (1 fit) | 41.7% (1 fit) |
| Patches people checked | 55.5% (3 fits) | 73.9% (2 fits) | 74.8% (1 fit) |
| Patches people checked, with the count | 66.7% (1 fit) | 77.6% (1 fit) | 79.9% (1 fit) |
| Grown patches | 56.8% (3 fits) | 70.5% (1 fit) | 70.2% (1 fit) |
| Grown patches and healthy traces | 60.4% (1 fit) | 76.3% (1 fit) | 70.0% (1 fit) |
| **Linked patches: grown, checked and linked** | 65.7% (2 fits) | 79.7% (2 fits) | 78.0% (1 fit) |
| The same plus the healthy traces | 65.5% (1 fit) | 80.8% (1 fit) | 77.2% (1 fit) |
| Surface tracks alone, no patches | 60.1% (2 fits) | – | – |
| Checked patches and every surface track | 65.3% (3 fits) | 63.8% (1 fit) | – |

| Difference in points | z 9900–10900 | z 13400–14400 | z 8000–9000 | All regions, 95% interval |
|---|---:|---:|---:|---:|
| Linked patches, against checked patches | +10.2 | +5.9 | +3.2 | +6.4 (+4.2 to +8.6) |
| Linked patches, against grown patches alone | +8.9 | +9.3 | +7.7 | +8.6 (+6.3 to +11.0) |
| With healthy traces, against checked patches | +10.0 | +7.0 | +2.4 | +6.5 (+4.1 to +8.9) |
| With healthy traces, against the same without the count | +5.1 | +4.5 | +7.3 | +5.6 (+3.7 to +7.5) |
| Grown patches alone, against checked patches | +1.3 | -3.4 | -4.5 | -2.2 (-4.6 to +0.1) |
| Checked patches with the count, against without | +11.2 | +3.8 | +5.1 | +6.7 (+4.6 to +9.1) |
| Checked patches with the count, against linked patches | +1.0 | -2.1 | +2.0 | +0.3 (-1.4 to +2.1) |

![One slice of PHercParis4 with the sheets of two fits. With patches checked by people 50 of 239 human points lie on the wrong sheet, with patches checked by nobody none does.](../results/no-human.jpg)

*z 10343. Blue: the sheets of the fit. Dots: points people marked on a sheet, never shown to a fit. Green is right, red is on the wrong sheet. People marked more points here than in any other slice, and I had picked the place for an older picture. The score of the whole region is 65.7, against 55.5 with checked patches.*

- **Which rules came first.** The [plan for the linked patches](../src/winding/plans/grown-counted.md) was written before their fits. For the rows without patches and with checked ones that is not so: eight of those eleven fits are older than the first of these plans. I saw the first result with grown patches by chance, then fixed rules for [the other two regions](../src/winding/plans/no-human.md) and for the [counted windings](../src/winding/plans/counted-windings.md). **Linked patches beat patches people checked by 6.4 points on average (95% interval 4.2 to 8.6), and they are ahead in all three regions.** The counted windings make the difference: without them grown patches are 2.2 points behind (95% interval -4.6 to +0.1). With the healthy traces added it is 6.5 points (95% interval 4.1 to 8.9), also ahead in all three. **One claim failed:** [without the count](../src/winding/plans/automatic-mix.md), grown patches and healthy traces together are not better than checked patches. They are 0.9 points ahead on average (95% interval -1.4 to +2.9), but behind in the third region.
- **Every fingerprint in [the list](../src/winding/plan-hashes.txt) has its plan here now.** Four of them came late, after v0.22.0, because nothing finished came of them:
  - [regrow.json](../src/winding/plans/regrow.json), a cutter that ties its pieces together again: dropped before the test, because it also joined across real switches.
  - [tracks-0332.md](../src/winding/plans/tracks-0332.md), the team's best fit of PHerc0332 with every track kept: never run.
  - [light-traces.md](../src/winding/plans/light-traces.md), unchecked traces with less weight on top of checked patches: never run. With full weight, one fit each in the first two regions, uncut traces score 63.0% and 71.9%, cut ones 60.6% and 71.2%, checked patches alone 55.5% and 73.9%.
  - [healthy-traces.md](../src/winding/plans/healthy-traces.md), only the healthy ones on top of checked patches: stopped half-way. 56.5% (3 fits) and 76.3% (1 fit), so +1.0 points (95% interval 0.2 to 1.9) and +2.4 (1.0 to 4.5). The third region, which was to decide, has not been run.

  The fingerprint of [p332-fit.md](../src/winding/plans/p332-fit.md) belongs to the text above its line. The fits of [checked patches plus the automatic set](../src/winding/plans/checked-plus-auto.md) I have not run.
- **The count helps checked patches too.** With the winding steps of `link_windings.py` beside them they gain 6.7 points (95% interval +4.6 to +9.1; by region +11.2, +3.8, +5.1), as the [claim](../src/winding/plans/checked-counted.md) said. My second claim failed: they do not beat the linked patches. The difference is 0.3 points for them (95% interval -1.4 to +2.1; by region +1.0, -2.1, +2.0). So on average people's patches no longer make a measurable difference; in the third region they are 2.0 points ahead (0.6 to 3.8). If you have some, run `link_windings.py` [over them](#check-the-traces-you-already-have), keep every patch, and put `out/linked/drawn_control_points.json` beside them with the two settings from above.
- **By kind of annotation.** The score is the mean of three kinds of human points: arcs within a slice, fibres that run up the scroll, and marks that count windings. In this order:

| Arcs / fibres / winding marks, % | z 9900–10900 | z 13400–14400 | z 8000–9000 |
|---|---:|---:|---:|
| No patches | 29 / 16 / 41 | 27 / 25 / 36 | 53 / 30 / 42 |
| Patches people checked | 73 / 29 / 64 | 88 / 44 / 89 | 99 / 49 / 76 |
| Patches people checked, with the count | 76 / 40 / 84 | 87 / 54 / 92 | 100 / 48 / 92 |
| Grown patches | 72 / 25 / 74 | 94 / 44 / 73 | 96 / 41 / 73 |
| Grown patches and healthy traces | 80 / 27 / 74 | 93 / 47 / 89 | 95 / 44 / 71 |
| **Linked patches: grown, checked and linked** | 81 / 36 / 80 | 93 / 53 / 93 | 99 / 47 / 88 |
| The same plus the healthy traces | 79 / 37 / 80 | 96 / 53 / 94 | 97 / 46 / 88 |
| Surface tracks alone, no patches | 71 / 39 / 70 | – | – |
| Checked patches and every surface track | 83 / 41 / 71 | 75 / 49 / 67 | – |

- **One caution.** In z 9900–10900, 44% of the points on arcs lie within half a voxel of an unchecked trace. So the arcs may favour the two rows with healthy traces. Fibres and winding marks do not have this problem.
- **What every fit gets:** umbilicus, outer shell, surface normals and winding inference. The first two were made by people, the last two are the team's own automatic inputs. So the row without patches shows how far the team's winding model gets on its own. All rows share one thing: the team placed the rays of that model with a fit that had checked patches. The fitter reads only the rays and where they cross a sheet, not the winding numbers of that fit. The [title fit](#does-it-find-real-text) has no winding inference at all.
- **Lattice-unroll alone counts better than any fit without it.** People marked places in PHercParis4 and noted how many windings apart they are. In its own finished surfaces 84.9%, 98.7% and 96.0% of these pairs are exactly right, in the fit with checked patches 77.9%, 96.3% and 76.5%. With linked patches the fit gets closer: 84.0%, 100.0% and 95.1%. In the second region that is every single one of 864 pairs.
- **A second measure.** Johannes Pfeffer's independent [spiralfiteval](https://github.com/jo-tud/spiralfiteval) judges the finished surfaces. Per winding, fits from linked patches slip to a neighbouring sheet in 7.9%, 0.0% and 2.9% of the places people marked, fits with checked patches in 12.9%, 2.2% and 5.5%. Along human fibres they jump 10.8, 9.1 and 8.8 times per 1,000 voxels, against 12.4, 9.3 and 9.8. With the count beside them, checked patches do as well as linked ones: 7.1%, 0.7% and 2.5%, and 10.5, 8.9 and 8.8 jumps. [All of it](../results/fit-surfaces.json)
- **Somebody else's fit doesn't settle it.** LynnHenry gave a fit of another scroll winding steps too, taken from the team's winding model. They looked clearly better at first, but LynnHenry does not count that as reliable: a control with patches shifted by half a sheet failed, also after a rerun with the surface normals, and the fit it was compared with had no winding steps at all. [Recipe and checks](https://huggingface.co/LynnHenry/s4-spiral-fit-PHerc0125)
- **PHercParis4 is a kind case.** Its checked patches mostly come from the same grower, and its tracks from a 2.4 µm scan.
- **A second scroll.** On PHerc0139 (z 4500 to 6000) the counted windings made no difference, one fit each. Two neighbouring published windings come out exactly one apart in 89.9% of the places with them and in 89.6% without. By version 1.1 of AndreasHad's unrolling it is 89.4% (95% interval 88.8 to 90.0) and 89.1% (88.4 to 89.8). Over all distances the fit without them even agrees with him better, on 59.7% of the pairs against 54.0%. Both fits already get winding steps from the team's winding model, and his numbers come from a newer version of it, so this judge may lean towards the fit without the count. By itself the count does better than any of my fits there: 95.3% of the neighbours, where both turns have a track nearby. [Numbers](../results/pherc0139-fits.json)
- **On PHerc0332 the count alone falls behind.** On a typical ray lattice-unroll finds 53 windings, the team's fit FR20 has 58. Held against lines that people traced, [the fit is right more often](#do-the-winding-numbers-agree-with-people). Lattice-unroll takes the next track outward for the next winding, so where the tracks miss a sheet it counts one too few.
- **On PHerc0332, the scroll the team fits itself, patches and count from these tools help a little.** The team judges its fits on 51 lines traced by hand, each on one sheet for about three turns. [My recipe of November](https://github.com/praysimanjuntak/windcon/releases/tag/annotation-free-0332) uses no human work on this scroll but the axis, the winding sense and the radius of the core. I added patches and winding steps from the two commands and kept every track. They read a newer track file of the team here, `surface_m7_tta_L2_th0.3`, not the one that `grow_patches.py` fetches by itself. One fit each, z 1820–4450, the team's own scorer:

  | Points of a line on one winding | within a quarter | within half | jumps per 1,000 points |
  |---|---:|---:|---:|
  | The recipe alone | 55.7% | 84.4% | 1.27 |
  | With these patches and steps | 58.0% | 85.1% | 0.63 |
  | *The team's FR20, a fit of the whole scroll* | 60.0% | 88.0% | 1.06 |

  Within a quarter winding the gain is clear, 2.3 points (95% interval 1.0 to 3.6, drawing the lines again). Within half a winding it could be chance: 0.7 (−0.04 to 1.5). **Of my three [claims](../src/winding/plans/p332-fit.md) one held,** more within a quarter. Two failed: at least 1 point more within half a winding, and level with FR20 there. The fit also jumps half as often, less on 37 of the 51 lines and more on 6, but I had not claimed that. FR20 is no like-for-like rival: a fit of few slices gets more steps per slice than one of the whole scroll. [Every line](../results/p332-fit.json)

### Against the team's own fibre strips

The prize page asks for this comparison. The team's networks follow papyrus fibres and lay a narrow strip of surface along each of them, without a person. Bruniss [published them](https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/fiber_strips/101526/) for PHercParis4: 31,389 that run round the scroll and 29,519 that run up it, overlaps taken out. I gave them to the same fitter in place of the patches, and left out the points with an expected error of 2 or more, as [he advises](https://discord.com/channels/1079907749569237093/1559046849489408000/1560273058395332709). The [rules](../src/winding/plans/fibre-strips.md) were written before the first fit, but their fingerprint went online only after five of the six scores. One fit each:

| Score | z 9900–10900 | z 13400–14400 | z 8000–9000 | Mean |
|---|---:|---:|---:|---:|
| Strips round the scroll | 54.2% | 58.4% | 57.9% | 56.8% |
| All strips | 51.7% | 59.7% | 63.7% | 58.4% |
| Strips round the scroll, counted, jumping ones left out | 50.3% | 56.9% | 48.3% | 51.8% |
| Strips round the scroll, counted, jumping ones [cut](../src/winding/plans/cut.md) | 60.0% | 70.5% | 60.4% | 63.6% |
| Patches people checked | 55.5% | 73.9% | 74.8% | 68.0% |
| **Linked patches** | **65.7%** | **79.7%** | **78.0%** | **74.5%** |

- **The linked patches are ahead in all three regions,** by 17.7 points on average (95% interval 12.9 to 21.6), as I had claimed. Which strips count was settled by the first region, where the ones round the scroll do better alone. Over all three regions all strips together are a little better, and the linked patches are 16.1 points ahead of them (12.7 to 19.4).
- **If every point counts once, the strips lead,** by 8.3, 0.7 and 7.7 points, 5.6 on average (95% interval 3.6 to 7.5). Over 90% of the points lie on fibres. The mean of the three kinds was [named as the main number](../src/winding/plans/no-human.md) three days before the strips were fitted.
- **The strips do help.** On top of the team's winding inference they bring 23.7 points (19.7 to 26.9).
- **What the strips know best are fibres.** Arcs / fibres / winding marks, in %: strips round the scroll 60 / 41 / 61, 70 / 42 / 63, 59 / 51 / 65; all strips 58 / 48 / 49, 74 / 55 / 51, 78 / 57 / 56; linked patches 81 / 36 / 80, 93 / 53 / 93, 99 / 47 / 88. **On fibres alone all strips together are ahead of the linked patches, by 7.6 points (95% interval 5.7 to 9.5).** The hidden fibres were traced by hand along the same kind of thing the networks follow, so this kind favours the strips a little.
- **Counted, the strips got worse. That claim failed.** I had claimed that `link_windings.py` would make them better in every region. They lose 5.0 points on average (95% interval of the difference −10.0 to +0.1; by region −3.9, −1.4, −9.7). It leaves out a strip that jumps, and that was 62%, 43% and 55% of them. But in the median 77% to 81% of such a strip lie on one winding.
- **So the tool can cut now:** `--cut` takes out 40 voxels around the place where the winding changes and keeps the rest. That leaves 68%, 79% and 73% of the strips' vertices instead of 30%, 44% and 34%. Cut strips are ahead of left-out ones in every region (+9.7, +13.6, +12.1), as claimed. They also beat the strips without any count, by 6.8 points (3.6 to 9.5).
- **samvsn had run the same test before me,** and his scores were already public when I wrote my rules. He gave the fitter all strips, the overlapping ones too, and gets 53.3%, 62.8% and 65.5%. His patches and mine are ahead of that in all three regions. He also found that the upright strips lie on the back of the sheet, 33 µm further out than his patches. [His page](https://github.com/samvsnvsn/sheetvote/blob/main/docs/SPIRAL.md)
- **A limit.** The strips were made for tracing, and for fits that get many other inputs too. Nobody says they are meant to stand alone. The plan also names second fits of the checked and of the linked patches in the last region. I have not run them.

### Finished windings instead of a count

samvsn's patches gain 5.2 points when the finished windings of [sheetwalk](https://github.com/musicowololo-source/sheetwalk) number them instead of his own count. So I gave the linked patches the same numbers. Same patches, same fitter, only the winding steps are exchanged. The [plan](../src/winding/plans/finished-windings.md) came first, one fit each:

| Score | z 9900–10900 | z 13400–14400 | z 8000–9000 | Mean |
|---|---:|---:|---:|---:|
| Linked patches, with their own count | 65.7% | 79.7% | 78.0% | 74.5% |
| The same patches, numbered by sheetwalk | 66.0% | 78.9% | 78.7% | 74.5% |
| The same, plus the team's strips round the scroll | 67.8% | 81.2% | 78.3% | 75.8% |
| **Both sets of patches, mine and samvsn's, numbered by sheetwalk** | **71.2%** | **82.8%** | **79.8%** | **77.9%** |

- **For these patches it makes no measurable difference. My claim failed.** +0.0 points (95% interval −1.4 to +1.3) on average, by region +0.2, −0.9, +0.7. Lattice-unroll's count, which `link_windings.py` uses, was already as good here.
- **Repaired since.** The three rows with sheetwalk's numbers were fitted with v0.22.0, which numbered points behind holes in finished windings wrongly. For my patches that hardly matters: with v0.22.1 0 of 9,822, 73 of 20,353 and 0 of 15,145 get another number, and 22, 359 and 182 more take part. I have not fitted these rows again, and I have not counted the strips and samvsn's patches again.
- **By people's marks sheetwalk counts better.** Two marks of one row are the right number of windings apart in 85.0%, 99.6% and 84.4% of the pairs by lattice-unroll's tracks (its finished surfaces, [above](#evidence-from-fits), do better in the third region), and in 88.0%, 99.7% and 98.0% by sheetwalk. It also has a number for nearly all of them, 97%, 99% and 96%. Lattice-unroll, whose tracks have gaps, has one for 74%, 65% and 50%.
- **What it saves is the count.** `link_windings.py out --windings PHercParis4/windings --axis umbilicus.json --z 9900 10900` needs no surface tracks and takes minutes. sheetwalk has numbered 21 scrolls.
- **One caution.** sheetwalk's weights were chosen on slices 8,448 to 11,520 of this scroll. Only the second region is free of that.
- **On top of patches the team's strips bring nothing measurable, by the [rule](../src/winding/plans/all-together.md) I had fixed:** it asked for a lead in every region. The difference is +1.3 points (95% interval +0.3 to +2.3), by region +1.9, +2.3, −0.3. By kind (arcs / fibres / marks): 77 / 39 / 87, 96 / 53 / 94, 97 / 50 / 88, without the strips 77 / 36 / 85, 92 / 51 / 94, 98 / 49 / 89.
- **Take both sets: 77.9%.** Here samvsn's patches ([spiral-v1](https://github.com/samvsnvsn/sheetvote/releases/tag/spiral-v1), his input WK) lie beside mine, and sheetwalk numbers all of them. That gains 3.4 points over mine alone (95% interval 1.7 to 5.5). By region it is 5.2, 4.0 and 1.1 points, and in the last one the gain could be chance. His patches alone reach 76.5% in his own fits. I had fixed both claims in the [plan](../src/winding/plans/both-sets.md), and both held. **The highest score I know of is samvsn's, from the same day:** 73.0%, 84.0% and 80.0%, on average [79.0%](https://github.com/samvsnvsn/sheetvote/blob/main/docs/SPIRAL.md), with his patches, mine and the team's strips in one fit. Without mine it is 77.8%; by the rule he had fixed that difference does not count as better (+1.1, 95% interval −0.0 to +2.2).

[Every score of both sections](../results/fibre-strips.json)

### The same place in several fits

**A picture of one place proves little, so a rule chose it.** In each region I took the slice with the most hidden human points, and there the square of 400 × 400 voxels that holds most of them. The sheet on the right is the one through the middle of the longest line of points in that square.

![The same place of PHercParis4 in three spiral fits, in a cut across the scroll and on the sheet. The fit from hand-checked patches has 50 of 239 marked points on the wrong sheet and cuts through a bundle of sheets, the one from the team's fibre strips has 2, the one from OneSheet and sheetvote patches none](../results/side-by-side.jpg)

*First region, slice 10343. Hidden human points on the wrong sheet: 2 of 239 with the team's fibre strips, 50 with patches people checked, none with OneSheet and sheetvote patches. In the frame, the fit from hand-checked patches cuts through a bundle of other sheets.*

**Is this the worst spot of the middle fit? No.** In the whole slice it is much the same:

| Marked points on the wrong sheet | this square | the whole slice |
|---|---:|---:|
| Fit from the team's fibre strips | 2 of 239 | 21 of 712 |
| Fit from hand-checked patches | 50 of 239 | 147 of 712 |
| Fit from OneSheet's linked patches | 0 of 239 | 11 of 712 |
| Fit from OneSheet and sheetvote patches | 0 of 239 | 2 of 712 |

**In the other slice of this region it is the other way round.** People marked such lines in only one more slice there, 10604. In its densest square OneSheet's linked patches have 11 of 149 points on the wrong sheet, the fit from checked patches 4; in the whole slice 13 and 5 of 517.

**Nearest to the right sheet is not yet close to it.** The picture only asks which sheet is nearest. The score also asks that the sheet passes within 58 µm of the point. By that count 42% of the points on such lines fail in the first region with the strips, 27% with checked patches, 19% with linked ones and 15% with both sets; in the second region 26, 12, 7 and 1%, in the third 22, 1, 1 and 4%.

![The densest place of the second region in four fits. All of them have all 42 marked points on the right sheet](../results/side-by-side-2.jpg)

*Second region, slice 14068. Here no fit is better than another: 0 of 42 points on the wrong sheet with all four.*

![One whole turn of the scroll in three fits. With the team's fibre strips and with hand-checked patches the left end hangs in empty space, with OneSheet and sheetvote patches it lies on papyrus](../results/whole-turn.jpg)

*The same sheet of the first region once round the scroll, 13 cm long and 8.6 mm high, above from the front, below cut in the slice. In the first two fits the left end hangs in empty space. That the third lies on papyrus there does not prove that it is the right sheet: people marked no points at that end.*

- **The yellow line does not lie on papyrus everywhere, with none of them.** A fit gives a smooth surface near its sheet, it is not pressed onto it. What counts is the sheet it is nearest to.
- **With OneSheet's linked patches alone** none of the 239 points in the first region is on the wrong sheet either. The [slice is here](#evidence-from-fits), but I no longer have that fit's model, so I cannot show its surface.
- **Make it from your own fits:** [fit_views.py](../src/winding/fit_views.py) with `--through`, then [side_picture.py](../src/winding/side_picture.py). For a whole turn add `--length 20000` and use [turn_picture.py](../src/winding/turn_picture.py).

### Somebody else repeated the test

samvsn makes [sheetvote](https://github.com/samvsnvsn/sheetvote). It traces every place about five times from the team's surface prediction, and the tracings vote on where a patch changes its sheet. He ran the test above with his patches: the same three regions, the same fitter, the same hidden points. From [his page](https://github.com/samvsnvsn/sheetvote/blob/main/docs/SPIRAL.md) of 27 December, 19:20 UTC:

| Score on people's hidden points | z 9900–10900 | z 13400–14400 | z 8000–9000 | Mean |
|---|---:|---:|---:|---:|
| No patches, his fits | 30.9% | 28.4% | 39.6% | 33.0% |
| Patches people checked, his fits | 56.6% | 73.5% | 74.6% | 68.3% |
| His patches, windings counted by his tool | 62.1% | 78.3% | 73.5% | 71.3% |
| The same, the team's winding model votes in the count | 62.8% | 80.1% | 77.6% | 73.5% |
| **His patches, numbered by the finished windings of [sheetwalk](https://github.com/musicowololo-source/sheetwalk)** | 70.6% | 80.8% | 78.0% | **76.5%** |
| OneSheet's linked patches, my fits | 65.7% | 79.7% | 78.0% | 74.5% |

- **My starting points hold.** His fits without patches and with checked ones come out within 2.4 points of mine.
- **His best input is now ahead of mine,** by 2.0 points in the mean here, and by 3.3 with the team's strips beside his patches. With counts made by the tools themselves mine stays ahead of his. The better numbers alone bring him 5.2 points (95% interval 2.9 to 7.5). One caution he gives himself: sheetwalk's weights were chosen on slices 8,448 to 11,520 of this scroll, which takes in the first region and half of the last.
- **On a prize scroll his patches are better.** In PHerc0800 (z 11000–12500) he also fitted 17,493 patches that these tools grew and checked, with his own count of the windings and the team's middle line. The judge there is ATLAS-15k: how much of the area of patches that no fit has seen lies on one winding? Without patches it is 34.7%, with these 75.9%, with [sheetstack](https://github.com/brilliantnodes/sheetstack)'s input 85.2%, with his own patches 85.9%, and 87.8% with sheetwalk's numbers. So of the four inputs these come last.
- **Both sets together, counted by his tool,** reach 70.6% and 81.3% in the first two regions. The third he has not run. With sheetwalk's numbers they reach 71.2%, 82.8% and 79.8% in [my fits](#finished-windings-instead-of-a-count), and with the team's strips beside them 73.0%, 84.0% and 80.0% in his. OneSheet's patches add 1.1 points to that, and by the rule he had fixed that is no clear difference.
- **He cuts where I leave out.** If the count changes on a patch, `link_windings.py` drops it whole. He cuts it there. With his patches that is worth 5.0 points in the first two regions (95% interval 3.0 to 7.4). Since 28 December [`--cut`](#against-the-teams-own-fibre-strips) does that here too.
- **Parts of OneSheet are in his tool.** It counts with lattice-unroll in the settings of `link_windings.py`, links the pieces with `link_windings.py` itself, and uses OneSheet's two slip detectors as a second check.

### What is not mine

Growing patches from tracks is Villa's method, and the team [fits PHerc0332 with such patches](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/). Counting windings is Matt Watts' lattice-unroll (MIT). Rotem Ash came first with winding hints made from OneSheet's pieces, in his [wraplink](https://github.com/rotem4997/wraplink). New here: the comparison with checked patches, the better start, the check that needs no truth, the settings under which counted windings help the fitter, and both tools.

## Follow one sheet from a point

Sometimes you need one place and not a whole fit: where two sheets touch and a trace goes wrong, or where you want to know which sheet a letter belongs to. Give a point, get the sheet around it, 4.4 mm across:

~~~bash
SRC=https://raw.githubusercontent.com/praysimanjuntak/onesheet/v0.22.1/src/winding
SCAN=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr
uv run $SRC/follow_sheet.py $SCAN out X Y Z
~~~

X Y Z are full-size voxels of the scan, as VC3D shows them, and `out` gets a tifxyz. It reads about 150 MB of CT for each point and takes two to three minutes, without a graphics card.

**How it works.** It looks at the papyrus itself. No surface prediction, no tracks, no trained model. Starting at the point it flattens the CT along the surface found so far, reads how the layers still lean and how far neighbouring depth profiles are shifted, corrects the surface and widens the circle. Links that no smooth surface can satisfy lose their say. Seismologists follow rock layers this way ([Wu and Fomel 2018](https://doi.org/10.1190/geo2017-0830.1)).

**It prints how well its six runs agree.** That is only a hint. On hand-traced fibres the surface lasts longer where 90% of them agree within 1 mm (1.6 against 0.8 mm in PHerc0139, 1.2 against 0.8 in PHerc0332). In the blind test below it was no help at all.

### A blind test by somebody else

AndreasHad picked twelve points in PHerc0139 where one sheet touches the next and his own unrolling leaves the papyrus soon after. Through each point runs a fibre that people traced by hand. He told nobody which, until everybody's surfaces were in. Then he walked along it and noted where the surface is more than 42 µm away:

| | Median way until it is off | Still on after 2 mm |
|---|---:|---:|
| **follow_sheet.py** | **1.45 mm** | 2 of 12 |
| AnonymousCat's CT tracer | 0.63 mm | 2 of 12 |
| VOLUTA v1.1, AndreasHad's own unrolling | 0.50 mm | 1 of 12 |

- **A hard test for everybody.** He took places where his own goes wrong, so his number is low by choice. "Nearly always the neighbour touches and we all climb over," [he writes](https://discord.com/channels/1079907749569237093/1243576621722767412/1586343399177330728).
- **By eye** he finds three of the twelve fine to their end (4, 8 and 9). At 5 the surface climbs a wave of the neighbour right at the start and is back after 0.3 mm. [His scores](../results/follow-blind-scores.csv) and [notes](../results/follow-blind-notes.csv)
- **What failed:** I had marked six of the twelve as trustworthy because the six runs agreed there. They lasted 1.2 mm in the median, the others 1.7.
- **What I knew before:** the settings came from hand-traced fibres elsewhere in this scroll, none closer than 9.4 mm to any of the points. The [plan](../src/winding/plans/follow-blind.md) was fixed before the twelve were computed. It is the second one: the [first method](../src/winding/plans/follow-blind-first.md) built surfaces from tracks, gave none at four of the points, and was dropped.

### Forty walks that AnonymousCat drew

His [Papyrus Ridge](https://github.com/waleed2247/papyrus-ridge-tracer) follows sheets through the CT as well. To test it he drew [40 walks](https://github.com/waleed2247/papyrus-ridge-tracer/blob/554d9bee8cf01415a3de5619433c1f9ad61f3ab3/continuation/contact139/recovery/PUBLIC.md) along hand-traced fibres in PHerc0139, each past a place where two published unrollings disagree, and he published them with a recipe to rebuild them. Both tools got the same point and the same scan, at 9.4 µm. Again a walk is over where the surface is more than 42 µm away:

| 40 walks | follow_sheet.py | Papyrus Ridge | with his repair step |
|---|---:|---:|---:|
| Mean way, counted up to 2 mm | **1.34 mm** | 1.06 mm | 1.08 mm |
| Median way | **1.49 mm** | 1.03 mm | 1.02 mm |
| Still on after 1 mm | **25** | 21 | 22 |
| Still on after 2 mm | **10** | 6 | 7 |

- **Both claims fixed before held.** The mean is 0.29 mm longer (95% interval 0.08 to 0.50), and more walks reach 2 mm. Mine lasts longer on 24 walks, his on 11. [Plan](../src/winding/plans/follow-forty.md) · [every walk](../results/follow-forty.json)
- **The same from my own 84 starts** in that scan: 1.11 against 0.87 mm (difference 0.13 to 0.35). This comparison had no plan. [Every start](../results/follow-both-84.json)
- **His is much faster:** a surface takes nine seconds after the download, mine two to three minutes.
- **Two methods tell more than one, but not enough.** Beyond 0.5 mm mine is right at 78% of the places where the two lie within 37 µm of each other, and at 51% of the others. From my 84 starts it is 71% and 58%. So where they part, look twice. Where they agree, still look.
- **His numbers can be repeated.** On my computer 28 of his 40 surfaces come out bit for bit, and all 40 lengths to within one voxel.
- **Limits.** One scroll, and both tools were built on it. One of the 40 points lies 1.8 mm from a place I had used to choose settings. Without it the difference is 0.25 mm (0.04 to 0.47).

### A referee between two unrollings

**In short: a hint, not a referee.** Where a person could decide by eye it gives the same answer at 9 of 11 places, never the opposite. At my hundred places it is right at 54 of 62 answers. At 78 places that somebody else chose it is right at only 28 of 51.

AndreasHad ([VOLUTA](https://github.com/AndreasHad04/voluta-pherc1451)) and Abd Elilah ([spiral-fit-repair](https://github.com/TAUIL-Abd-Elilah/spiral-fit-repair)) both unrolled PHerc1451. Abd Elilah [lists the places](https://tauil-abd-elilah.github.io/spiral-fit-repair/places/all/) where the two part. At twenty of them AndreasHad looked in the scan which one stays on the sheet, with the marks shuffled, and could decide eleven. follow_sheet.py only got the point before they part:

| Place | 4 | 5 | 6 | 8 | 9 | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| By eye | A | A | A | A | A | A | A | A | A | E | A |
| follow_sheet.py | A | – | A | A | A | – | A | A | A | E | A |

*A: AndreasHad's sheet goes on right. E: Abd Elilah's. –: the surface reaches neither mark.*

**The same answer at 9 of 11, never the opposite.** There the surface ends 13 to 39 µm from the right mark and 58 to 134 µm from the other. At 5 it misses the limit of 42 µm by one, at 10 it loses the sheet. No setting was ever chosen on this scroll, and the [rule was fixed before](../src/winding/plans/follow-1451.md).

![Two places in PHerc1451 where the unrollings part. From the common point the surface follows the papyrus to the mark that was also chosen by eye](../results/referee.jpg)

**On a hundred more places one answer in eight is wrong.** The eleven were places that a person could decide by eye, so probably the easy ones. So I also let the team's hand-traced fibres decide. In PHerc0139 Abd Elilah lists 9,811 places where the two unrollings part. At 236 of them such a fibre runs along one mark and clearly not along the other. I drew 100 by a fixed rule and gave the tool a point on the fibre 1 mm before, and both marks:

| 100 places in PHerc0139 | Right | Wrong | No answer |
|---|---:|---:|---:|
| The fibre lies on AndreasHad's sheet | 26 | 4 | 20 |
| The fibre lies on Abd Elilah's sheet | 28 | 4 | 18 |
| **All** | **54** | **8** | **38** |

When it answers, it is right at 87% (95% interval 78 to 95%), and it has no favourite. Both claims of the [plan](../src/winding/plans/follow-hundred.md) held. The test says nothing about which unrolling is better, because AndreasHad had used such fibres for his. [Every answer](../results/follow-referee-PHerc0139.json)

**At somebody else's places the 87% did not repeat.** Abd Elilah, whose own unrolling is on trial here, went through his lists with a rule of his own. He found [94 places](https://tauil-abd-elilah.github.io/spiral-fit-repair/places/places_fibres_through_P.csv) where a hand-traced fibre decides. 16 of them are among my hundred, and at all 16 his answer is the same as mine. I ran the tool on the other 78, 57 in PHerc0139 and 21 in PHerc1451:

| | Right | Wrong | No answer | Right when it answers |
|---|---:|---:|---:|---:|
| My 100 places, start on the fibre | 54 | 8 | 38 | 87% |
| His 78 places, start P from his list | 28 | 23 | 27 | 55% (95% interval 39 to 70%) |
| The same 78, start on the fibre | 42 | 13 | 23 | 76% (63 to 89%) |

**Both of my claims failed.** Each time I had [fixed 80%](../src/winding/plans/follow-his-places.md) before the run. [Answers from his starts](../results/follow-referee-his-places.json), [from exact starts](../results/follow-referee-exact-start.json)

**The start matters a lot.** P is a point where the two unrollings agree, but it need not lie on the sheet that the fibre runs in. At 50 of the 78 places the fibre passes the surface through P at more than 20 µm. There the tool is right at 13 of 34 answers, at the other 28 at 15 of 17. At 21 of the 34 places where it is more than 45 µm, the scan shows a clear gap between the two, so there the fibre says nothing about the sheet of P. [Every start](../results/follow-referee-his-starts.csv) I saw this only after the answers. So I ran the same 78 again [with a new claim](../src/winding/plans/follow-exact-start.md) and only the start moved, onto the fibre. 13 of the 23 wrong answers turned right, but one answer in four is still wrong.

**So use an answer to see where to look in the CT, no more.** And put the start on the papyrus of the sheet you mean, not on a point of an unrolling. Two tools are better than one: where AnonymousCat's tracer (next paragraph) names the same unrolling, 11 of 12 are right.

**A second opinion where it gives none.** The same evening AnonymousCat ran a CT tracer of his own on these hundred places, by a [rule he had fixed](https://github.com/waleed2247/papyrus-ridge-tracer/commit/26a25017d13d51e88a9804e9aa198dfe93b44492) before he looked at the answers. It is sure at 37 places and right at 35 of them, so it answers less often than mine, but it is wrong less often too. Of the 38 places where follow_sheet.py gives no answer it decides nine, eight of them right. It also says which of my answers to check first: five of the eight wrong ones are among its first twenty. At the 78 places above it [answers 15 times](https://github.com/waleed2247/papyrus-ridge-tracer/blob/main/continuation/contact139/branch_review/TRANSFER_RESULTS.md), from the starts of the list, and is right 13 times. His [viewer](https://github.com/waleed2247/papyrus-ridge-tracer/tree/main/continuation/contact139/branch_review) shows the CT around both marks. These are his numbers, I have not run his tool.

It reads lists like Abd Elilah's. The surfaces and `answers.csv` land in `out`:

~~~bash
curl -LO https://tauil-abd-elilah.github.io/spiral-fit-repair/places/PHerc1451_all_places.csv
SCAN=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1451/volumes/20260319101107-2.399um-0.2m-78keV-masked.zarr
uv run $SRC/follow_sheet.py $SCAN out --places PHerc1451_all_places.csv --only 21 22 23
~~~

[All twenty answers](../results/follow-referee-PHerc1451.csv). At 1, 10 and 16 AndreasHad could guess whose mark was whose. The plan names a script of its own, follow_places.py. It became the option `--places` and gives the same twenty answers.

### How far does one point carry?

The judge is people again: fibres that the team's annotators traced by hand. The tool gets one point on a fibre and knows nothing else. How far along the fibre does its surface stay within 42 µm of it?

| | PHerc0139: starts | median | reach 1 mm | reach 2 mm | PHerc0332: starts | median | reach 1 mm | reach 2 mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All** | 84 | 1.2 mm | 61% | 28% | 90 | 0.9 mm | 45% | 12% |
| The six runs agree | 51 | 1.6 mm | 71% | 34% | 26 | 1.2 mm | 56% | 13% |
| They do not | 33 | 0.8 mm | 45% | 18% | 64 | 0.8 mm | 41% | 12% |

![CT along four hand-traced fibres, with the surface that was found from one point on each](../results/follow.jpg)

*Drawn by rule from the PHerc0139 starts: the quartiles where the runs agree, and the middle one where they do not.*

- **Another tool follows farther.** Kevin replayed these 174 starts with [Spiral CT](https://github.com/iamwangxi/spiral-ct-init/blob/main/docs/equal-input.md) and follow_sheet.py on the same CT (28 December). 2 mm are reached in 57 of 168 directions against 46 in PHerc0139 and in 60 of 180 against 22 in PHerc0332. Over patches with a known surface his covers 64.9% on average, mine 60.8%. These are his numbers, I have not repeated them.
- **Many slips are short.** In PHerc0139 the surface lies within 42 µm of the fibre for 76% of the way up to 2 mm around the point, and within half a sheet's spacing for 87%. This number was not planned before.
- **PHerc0332 was never used to build it.** In PHerc0139 the settings were chosen on 48 other starts. There they looked better than they turned out: 1.6 mm in the median, not 1.2.
- **The coarser scan is nearly as good.** From the same 84 starts in the 9.4 µm scan of PHerc0139 the median is 1.1 mm, and 54% of the walks reach 1 mm instead of 61% (95% interval of the difference -14 to -1 points). 22 of the 39 scrolls and pieces in the open data have no scan finer than 7.9 µm. This test had no plan fixed before. [Every start](../results/follow-PHerc0139-coarse.json)
- **Five claims were fixed before, two held:** the median lasts at least 1.2 mm in PHerc0139 and 0.8 mm in PHerc0332. What failed: that 45% of the walks reach 2 mm where the runs agree, and in both scrolls that these reach it more often than the others.
- **Against grown patches.** From 58 places where a patch of Villa's grower lies on such a fibre, one that passes our check: after 1 mm the patch is still on the fibre in 20% of the walks, follow_sheet.py in 67% (difference +36 to +60 points, claim held). Part of this is only the other face of the same sheet: patches run along the inner one, and 46 of the places lie on vertical fibres, which are on the outer one. At the 10 places on horizontal fibres it is 35% and 75%, too few to be sure.
- **Limits.** It sees 2.2 mm around the point and no further. Where papyrus is pressed so hard that no layers show, it guesses. And it follows the layer the point lies in, so put the point on papyrus, not next to it.

Every start and walk: [PHerc0139](../results/follow-PHerc0139.json), [PHerc0332](../results/follow-PHerc0332.json), [against patches](../results/follow-against-patches.json). The version of the tests stopped at one start in PHerc0332 with hardly any CT around it. That start and the one after it were computed once this was repaired. Plans, fixed before the tests: [PHerc0139](../src/winding/plans/follow-blind.md), [PHerc0332](../src/winding/plans/follow-0332.md), [patches](../src/winding/plans/follow-patches.md)

## Surface tracks in a spiral fit

**If your fit uses surface tracks, keep all of them.** Villa's default throws away every track point within 16 voxels of a patch. With that rule the fit came out worse than without tracks in both windows I tested, by 1 and 23 points. The team knows: [issue 3174](https://github.com/ScrollPrize/villa/issues/3174). **Whether tracks beat no tracks depends on the region**, so run both:

~~~bash
FIT_SPIRAL_CONFIG_OVERRIDES='{"input_use_tracks": true, "track_exclusion_radius": 0}' python fit_spiral.py ...
~~~

| Mean of human arcs, fibres and winding annotations | z 9900–10900 | z 13400–14400 |
|---|---:|---:|
| Checked patches in the fit | 9,174 | 14,484 |
| No tracks (default) | 55.5% | **73.8%** |
| Tracks, 16-voxel rule | 54.1% | 50.6% |
| Every track kept | **65.3%** | 63.8% |
| Seeds | 3 | 1 |

Keeping every track beats the rule by 11 points in the first window (95% +6 to +16) and by 13 in the second (+5 to +21). These intervals, and those below, draw whole annotations again 10,000 times.

**Compare them on human points you held back.** The satisfied patch area that the fitter prints is no guide. In the first window it is 78% without tracks and 77% with every track kept, although the held-out points favour tracks by 10.

Surface tracks are thin lines drawn automatically along the predicted sheets. The fitter drops those near patches "[so tracks only add constraints where trusted annotations don't already exist](https://github.com/ScrollPrize/villa/blob/main/spiral-fitting/descriptions.json)".

**When the rule came in.** The radius was 0 until 22 July 2026. Then [#1204](https://github.com/ScrollPrize/villa/pull/1204) set it to 16, the only track default it changed. On 30 August [#1651](https://github.com/ScrollPrize/villa/pull/1651) switched tracks off for everyone as "no longer useful". The [test fits before that decision](https://github.com/ScrollPrize/villa/tree/ecd2c46e6d4c97efb8f18b3b1e0af4cb5f66e3ce/spiral-fitting/configs) compared tracks on and off, but none of the 39 settings files there touches the radius. So the rule was on in all of them. Comments in the code still call a zero radius ["the usual"](https://github.com/ScrollPrize/villa/blob/ecd2c46e6d4c97efb8f18b3b1e0af4cb5f66e3ce/spiral-fitting/fit_spiral.py#L2586) and ["the common configuration"](https://github.com/ScrollPrize/villa/blob/ecd2c46e6d4c97efb8f18b3b1e0af4cb5f66e3ce/spiral-fitting/tracks.py#L2187).

**Why the rule hurts, as far as I can tell.** 34% of the tracks in the first window and 50% in the second run over a checked patch, and could carry its winding on to places without one. The rule cuts away exactly that part, so no track touches a patch any more. What is left has nothing to tell it which winding it lies on. It also reaches too far: neighbouring windings are only about 11 voxels apart here, and 29% and 22% of the dropped points lie on a sheet without any checked patch. [Counts](../results/dropped-tracks.json)

**Why tracks lost in the second window.** Without them the fit there has 0.99 windings per real one, so its count is right. With every track kept it has 1.12, with the rule 1.22. The tracks squeezed in windings that do not exist. In the first window the count was off without tracks too, 1.05, and kept tracks left it at 1.04.

### The first window in detail

![One slice in three fits. Without tracks 50 of 239 human points are on the wrong winding. With the 16-voxel rule 6 are, and the fit is torn at the lower left. With every track kept none is](../results/tracks.jpg)

*The same place in three fits, seed 1. Blue: the fit's sheets. Green: human points it keeps on their own winding. Red: points it does not. The place is the densest group of human arcs in this slice.*

I ran nine fits of PHercParis4 z 9900–10900 with the 9,174 checked patches of that window: 30,000 steps, three seeds each, everything else at Villa's defaults ([5a4388f](https://github.com/ScrollPrize/villa/tree/5a4388f)). No fit got the human arcs, fibres or winding annotations. They count a point as right within 0.45 winding and 6 voxels of the surface, which is Villa's own test.

| Mean of three seeds | No tracks (default) | Tracks, 16-voxel rule | Every track kept |
|---|---:|---:|---:|
| Points on 35 human arcs | 73.0% | 64.1% | **83.3%** |
| Points on 271 human fibres | 29.0% | 34.3% | **41.2%** |
| Points of 34 human winding annotations | 64.5% | 63.9% | **71.5%** |
| **Mean of the three** | 55.5% | 54.1% | **65.3%** |

- **Keeping the tracks beats no tracks in every seed**, by 9.2, 10.3 and 10.1 points (95% of the mean: +5 to +15). Seeds of one setup differ by 2.5 at most. That passes the [rule published before the fits](https://github.com/praysimanjuntak/onesheet/blob/4ce9a6c3817a73af83f9b1598082d3cc04ff1190/src/winding/fit_protocol.json).
- **With the 16-voxel rule, tracks look useless.** That is also what the team saw when it dropped them from its [PHerc0332 base fit](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/) on 5 December. The rule was on there too.

### The second window in detail

The same three setups in z 13400–14400, first seed:

| | No tracks (default) | Tracks, 16-voxel rule | Every track kept |
|---|---:|---:|---:|
| Points on 8 human arcs | **89.0%** | 60.1% | 75.1% |
| Points on 264 human fibres | 44.2% | 38.3% | **48.9%** |
| Points of 19 human winding annotations | **88.2%** | 53.5% | 67.4% |
| **Mean of the three** | **73.8%** | 50.6% | 63.8% |
| Slips per winding, on human chains | **2.2%** | 21.8% | 13.0% |
| All pairs of human points a right number of windings apart | **96%** | 51% | 60% |

Every track kept is 10 points behind no tracks (95% −17 to −4). So the advice to keep the tracks failed here, as the [plan](https://github.com/praysimanjuntak/onesheet/blob/0f1fc09a1d555239e0907fb4c2d60bec66f8286f/src/winding/fit_protocol.json) said the pages must report. Only the fibres, the broadest of the three, gained.

### Switching the tracks on at the end

A fit can also run without tracks and get them only for its last 5,000 steps. I compared that with the same 5,000 extra steps without tracks:

| Mean of human arcs, fibres and winding annotations, one seed | z 9900–10900 | z 13400–14400 |
|---|---:|---:|
| No tracks, 35,000 steps | 56.9% | 76.3% |
| Every track for the last 5,000 | 57.9% | 78.2% |
| The same at a tenth of the weight | 57.0% | 77.7% |

- **It did no clear harm in either window, and no clear good:** +0.9 points (95% −3.0 to +4.8) and +1.9 (−0.7 to +4.6). Only the fibres gain for certain, 4.4 and 6.7 points.
- **The surfaces get a little better.** Slips per winding fall from 13.9% to 11.7% and from 1.5% to 0.7%, and there are no more double sheets than before.
- **It costs some fit to the checked patches:** depending on their kind, 3 to 9 points of their area in the first window and 1 to 3 in the second.
- **It does not replace tracks from the start.** In the first window those gave 9 points, because they fix a winding the fit otherwise miscounts. Late tracks do not repair that any more.

~~~bash
FIT_SPIRAL_RESUME_PATH=first_run/checkpoint_fitted.ckpt FIT_SPIRAL_CONFIG_OVERRIDES='{"optimizer_num_training_steps": 35000, "input_use_tracks": true, "track_exclusion_radius": 0}' python fit_spiral.py ...
~~~

### What does it cost?

The fits of the first window, judged from their surfaces alone. The first four rows are Johannes Pfeffer's independent [spiralfiteval](https://github.com/jo-tud/spiralfiteval):

| Mean of three seeds | No tracks (default) | Tracks, 16-voxel rule | Every track kept |
|---|---:|---:|---:|
| Slips per winding, on human chains | 12.9% | 17.1% | **11.3%** |
| Jumps to another sheet per 1,000 voxels of human fibre | 12.4 | 11.8 | **10.8** |
| All pairs of human points a right number of windings apart | **78%** | 70% | 67% |
| Surface with two windings on one sheet | **1.2%** | 3.5% | 3.2% |
| Surface on papyrus (57% by chance) | 66.7% | 65.7% | 67.1% |
| Roughness, voxels | **3.2** | 4.9 | 4.3 |

![The CT on one winding of the same three fits. Without tracks it cuts through a stack of sheets and hangs in gaps. With tracks more of it lies on papyrus, with ripples](../results/tracks-surface.jpg)

*The CT on one winding of the same three fits, through the longest human arc of the group above. Without tracks the surface cuts through a stack of sheets at the left and hangs in gaps, the black areas. 55% of it lies on papyrus, no better than chance. With every track kept it is 63%, but the surface ripples.*

- **Kept tracks follow a single sheet better, not the count across many sheets.** Points far apart end up on the wrong count more often.
- **The surface gets rougher.** Expect more ripples where checked patches had already fixed it.
- **Against the 16-voxel rule it is better on all but one of these measures.** So if you use tracks at all, keep them.
- **You can finish without them.** I resumed three finished fits with tracks off for 5,000 more steps. They kept most of the gain (64.4%, against 56.5% with the same extra steps and no tracks at all) and agree better with the checked patches: 82% of the area of the `band-seed` ones instead of 77%.
- **In a scroll with wider gaps between its sheets** the rule may do less harm.

Every fit and score: [first window](../results/fit-scores.json), [second](../results/fit-scores-w2.json) · [Surface scores](../results/fit-surfaces.json) · [How the fits were set up](https://github.com/praysimanjuntak/windcon/blob/f8f20418da602dd1c4a83c181fef6c6ebc5c5018/experiments/spiral_fit/setup_ab.py): `sparse_V`, `sparse_TV` and `sparse_TVK`

## Which unchecked traces are healthy?

**PHercParis4.** The dataset's [`unverified_patches`](https://huggingface.co/buckets/scrollprize/datasets/tree/spiral/PHercParis4) are 40,782 auto-grown traces, 14,217 cm². [`trace-health.csv`](https://github.com/praysimanjuntak/onesheet/releases/download/v0.19.0/trace-health.csv) has one line for each:

| Column | |
|---|---|
| `trace` | its folder name in the dataset |
| `health` | the share of its quads that [the cutter](#cut-traces-for-a-spiral-fit) keeps, 0 to 1 |
| `area_cm2`, `pieces` | its whole area, and the number of pieces the cutter makes of it |
| `z_first`, `z_last` | the slices of what is kept, in 9.6 µm voxels (level 2). Empty if nothing is |

| Health | Traces | Area |
|---|---:|---:|
| 0.8 or more | 13,300 | 4,844 cm² |
| 0.5 to 0.8 | 6,895 | 3,164 cm² |
| Below 0.5 | 20,587 | 6,208 cm² |

**A healthy trace can go in whole.** Below 0.8, use the cutter, or look at the trace first. To take only the healthy ones of one region, compare the slices too: `awk -F, 'NR > 1 && $2 >= 0.8 && $5 < 10900 && $6 > 9900 {print $1}' trace-health.csv`.

### How well does it tell them apart?

Two random points of one trace that lie on different sheets are a wrong pair. A trace is sick here if more than 5% of its pairs are wrong. AUC says how often a sick trace has a lower health than one that is not: 0.5 is a coin toss, 1 is perfect.

| Judge | Traces | Wrong pairs, all | Health 0.8 or more | 0.5 to 0.8 | Below 0.5 | AUC | AUC of size alone |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reviewed surfaces, traces the cutter was not tuned on | 43 | 8.1% | **0.3%** | 7.6% | 15.3% | 0.98 | 0.67 |
| Reviewed surfaces, traces it was tuned on | 81 | 8.7% | 1.6% | 4.7% | 16.6% | 0.88 | 0.24 |
| Fit, z 13400–14400 | 4,360 | 16.0% | **5.8%** | 16.5% | 32.3% | 0.81 | 0.53 |
| **Fit, z 8000–9000, pass mark fixed first** | 4,437 | 19.3% | **5.6%** | 16.6% | 28.4% | 0.81 | 0.53 |

- **The last row is the test.** I found this in the second fit window, after the fact, and checked it on the reviewed surfaces. Then I [fixed the pass mark](../src/winding/plans/trace-health.md) before the first fit of the third window ran: at most half the wrong pairs of all traces, and an AUC of at least 0.75. **It passed.**
- **The fits as judges.** Their only patches are ones people checked. They never saw the unchecked traces. A pair counts as wrong if the fit puts its points more than half a winding apart. In the checked patches that made them, both fits do that for 0.8% of the pairs. Their winding count is 0.9% and 1.3% off. 135 of the 40,782 traces also lie in the folder of checked patches; without them no number here moves by more than 0.4 points.
- **A healthy trace can still be sick.** By the fits' judgement 27% and 32% of the healthy ones have more than 5% wrong pairs, against 88% and 87% of those below 0.5. Slow climbs are what the cutter misses.
- **People kept the healthy ones.** Of 1,610 auto-grown traces that people checked and kept in the three fit windows, 86% are healthy and 6% are below 0.5. Of the unchecked ones it is 33% and 50%. That holds in every size class: 81% to 95% healthy against 28% to 68%. [Numbers](../results/accepted-health.json)
- **The winding count tells them apart about as well, by other signs.** AUC 0.84 and 0.79 in the last two regions with nothing but public tracks. Healthy traces that also pass the count have the fewest wrong pairs, 3.7% and 3.2%. [Numbers and commands](#check-the-traces-you-already-have)
- **A trace that falls into two good halves scores high.** Counting only its largest piece did not tell sick from healthy any better.
- **Large windings of PHerc0139** are a weaker case: its six best-kept windings have 15% wrong pairs, the other 31 have 33%.

[Every number](../results/fit-pairs.json) · [z 13400–14400](../results/fit-judge-w2.json) · [z 8000–9000](../results/fit-judge-w3.json)

## Cut traces for a spiral fit

**PHercParis4 and PHerc0139.** Cuts a trace at likely jumps and writes the pieces as tifxyz folders. Download the [kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.19.0/onesheet-clean.zip). With Python 3.13 and uv:

~~~bash
uv run --frozen clean_mesh.py auto_grown_20260421165403705_region_002 pieces
~~~

Pass your own tifxyz folder or a public mesh ID, or several at once, then a new output folder. For PHerc0139 add `--scroll PHerc0139` and pass a segment's full name, like `20260325000000-w046_20260325`, or a mesh in the voxels of scan 20260102150214 (2.4 µm) or 20250728140407 (9.4 µm). It downloads only the parts of the public Lasagna normals and sheet density that your mesh touches. Two traces took 56 seconds, a whole PHerc0139 winding five minutes. No CT, model or GPU.

- **Fit the pieces instead of the source, never both.** They are in 9.6 µm voxels (level 2), or in the voxels of the 9.4 µm scan if your trace was. They are already eroded by one cell, which Villa's fitter reads from `meta.json`. No vertex moves.
- **It throws away area.** A third on the 796 traces below, half on the 4,537 of the fit window. That is the price of clean pieces. The kit prints what it kept of each trace, which is also its [health](#which-unchecked-traces-are-healthy).
- It refuses a mesh when the public normals do not fit it. That usually means the wrong scroll. For PHerc0139 it can also mean other voxels: a trace on the 9.4 µm scan needs `"volume": "20250728140407"` in its `meta.json`. Patches grown before v0.22.1 lack it.
- `onesheet_origin_rc` in `meta.json` says where a piece sat in your trace. `onesheet_id` is also the number of its folder.
- **Pieces too small?** Rotem Ash's [fiberjoin](https://github.com/rotem4997/fiberjoin#pieces-of-a-cut-trace) can tie them together again where the fibres on both sides of a cut match. In his test on real OneSheet cuts it joined 59 of 180 that belong together, and none of 438 that don't.
- **PHerc0139 is already cut:** [all 37 published windings](https://github.com/praysimanjuntak/onesheet/releases/download/v0.18.0/onesheet-pherc0139.zip), in the voxels of the 9.4 µm scan.

### Every unchecked trace, already cut

[onesheet-paris4.zip](https://github.com/praysimanjuntak/onesheet/releases/download/v0.19.0/onesheet-paris4.zip) (283 MB) holds the 40,782 unchecked PHercParis4 traces as 53,067 pieces, 8,133 of 14,217 cm². (Its README says 71,652. That was my mistake, 18,585 of those numbers have no piece.) Unzip it into the kit's folder. This writes the pieces of slices 9900 to 10900 as tifxyz:

~~~bash
uv run --frozen fit_pool.py onesheet-paris4 9900 10900 patches
~~~

Nobody has checked these pieces. That they make a fit better than the uncut traces do is [not proven](#does-a-fit-get-better).

### How clean are the pieces?

Villa's fitter picks points inside a patch and pulls them onto one sheet. A wrong pair is two such points that lie on different sheets. I counted them against the three reviewed PHercParis4 bands, weighing every patch the way the fitter draws it.

| 796 other traces | Wrong pairs | 95% interval | Area kept | Typical piece, quads a side |
|---|---:|---:|---:|---:|
| As published | 8.1% | 1.8 to 13.0 | 100% | 553 |
| Cut every 32 rows and columns | 3.9% | 1.6 to 5.9 | 95% | 30 |
| v0.12 pieces | 5.2% | 1.6 to 7.5 | 93% | 482 |
| **This cut** | **1.2%** | **0.6 to 1.6** | **66%** | 114 |

So it does not win by dicing the mesh finer: its pieces are four times as wide as the tiles.

The difference to each of the others is clear of zero. 43 of the 796 traces lie over a reviewed band, so the intervals are wide. [Results](../results/fit-pairs.json)

**How it cuts.** It uses both released detectors. A cut needs one spot where either reaches its published cutoff. From there it follows the seam down to about a third of that score, then joins everything else with a [mutex watershed](https://arxiv.org/abs/1904.12654). Pieces under 50 quads are dropped.

**What was fixed first.** The recipe was chosen on the 237 SwitchBench meshes, and the pass mark [published before the run](https://github.com/praysimanjuntak/onesheet/blob/510b98219a314a25aba459c9e7599fc7d61eb3b2/src/winding/fit_protocol.json). It is the third recipe I tried on the 796: the first drew 1.3% and kept 60%, the second drew 1.7% and was dropped. So this is a fixed test, not a blind one.

**What it misses.** Jumps that climb slowly and evenly. Of 41 jumps planted in PHercParis4 it separated all that take up to two vertices, and left 27% of those that take four partly joined.

**Other scrolls.** I joined neighbouring curated windings with a known jump:

| | PHerc0139 | PHerc1667 | Needed |
|---|---:|---:|---:|
| Wrong pairs, jump over two vertices | 50% → 0.1% | 50% → 1.5% | at most 10% |
| Curated area kept | 64% | **38%** | at least 40% |
| Passed | yes | **no** | |

In winding `w046_20260325` I also knew one real slip. Against its neighbour `w045_2026012619`, wrong pairs fell from 25.6% to 5.3%, hardly better than cutting it into tiles (5.8%). [Results](../results/fit-other.json) The next section has a better test.

### Judged by someone else's unrolling

AndreasHad [unrolled all of PHerc0139](https://github.com/AndreasHad04/pherc139-unrolled) without any trace. Only the centre line of the scroll, a file of the team, was set by hand. So his sheet numbers can judge pieces that were cut from traces. This test used version 1.0, with 108 turns. I [published the rule](https://github.com/praysimanjuntak/onesheet/blob/0f4eaebd4e7946b46adb68142654f34e962082af/src/winding/wraps_protocol.json), then ran the cutter once over all 37 published windings, w023 to w059, with no option changed:

| PHerc0139 | Pairs on different sheets | Cut every 32 rows and columns | OneSheet | Area kept |
|---|---:|---:|---:|---:|
| **37 published windings** | 30.5% | 16.6% | **5.5%** | 60% |
| Rotem Ash's candidate trace | 40.5% | 21.1% | **1.5%** | 67% |

**It passed.** I had asked for at most a third of the wrong pairs of the published windings, and for fewer than the tiles leave.

- **Better than tiles on 35 of the 37,** all but w033 and w034.
- **His new version says the same, and on all 37.** For version 1.1 AndreasHad counted the scroll again and marked the tenth of it where he doubts the number. Without those places the numbers are 30.7%, 17.8% and **5.5%**, and OneSheet is better than the tiles on every winding. With them it is 31.6%, 18.5% and 5.8%. The [rule](../src/winding/plans/version-1-1.md) was fixed before I had his new turns. [Every winding](../results/fit-wraps-v11.json)
- **A newer cutter does better on this test.** samvsn ran his [sheetvote](https://github.com/samvsnvsn/sheetvote) over the same 37 windings, with my rule and my scoring script. [He gets](https://github.com/samvsnvsn/sheetvote/blob/main/docs/BENCHMARK.md#the-37-published-sheets-of-pherc-139-next-to-onesheet) 4.8% wrong pairs with 75.0% of the area. OneSheet has 5.5% with 60.5%, and these numbers came out the same for him. His tables were learned on this scroll, my cutoffs on PHercParis4. But there his tool keeps more too: 81.0% of the area of 4,793 unchecked traces against 58.7%, at about the same rate of mistakes.
- **The same picture with his second layers.** His release also has 153 smaller pieces for places where two layers share a turn. With them the numbers are 31.7%, 17.3% and 6.5%. That is a check made afterwards.
- **People saw the same jumps.** ElaiWK and milkem223 [found three places](https://github.com/ScrollPrize/villa/issues/3076) by eye in the CT where w045 and w046 leave their sheet and cross a gap. None of my pieces crosses any of them.
- **Both methods break at the same places.** 93% of the places where his number changes lie on one of my cuts. By chance it would be 57%. That is a check made afterwards.
- **It keeps less on some windings:** 27% of w035, 76% of w023.
- **The judge is not perfect.** His numbers come from an automatic unrolling, which can slip onto a neighbouring turn. On PHercParis4 the same steps put 96.3% of the points marked as one sheet on one number. Such errors count against every column alike.

![A trace that lies on two sheets, with the outlines of OneSheet's pieces. Nearly every piece has one colour](../results/independent-check.jpg)

*The trace by [Rotem Ash](https://discord.com/channels/1079907749569237093/1108134343295127592/1585303842168381543), shown with his permission. Colours: the sheet each point lies on, by AndreasHad's numbers (CC BY-NC 4.0). Black: OneSheet's pieces. Pale: cut away. Grey strip: where his numbering starts over.*

**A third tool agrees.** Rotem ran his own [fibre tracker](https://github.com/rotem4997/fiberjoin) over the cuts of his trace. It joined 11 pairs of pieces, and by AndreasHad's numbers all 11 lie on one sheet. Of the 17 tested pairs that lie on two sheets it joined none. One of the 11 is less stable in his stricter test. I had seen this trace before I wrote the rule, so it is an example, not a test.

[Every winding](../results/fit-wraps.json) · [How the numbers are read](https://github.com/praysimanjuntak/onesheet/blob/main/src/winding/wraps_check.py)

### Judged by a spiral fit

The reviewed bands reach only 43 of the 796 traces. So I also took spiral fits whose only patches are ones people checked, and let them judge every unchecked trace of a window.

| Pairs more than half a winding apart | As published | Cut every 32 rows and columns | OneSheet | Area kept | Checked patches |
|---|---:|---:|---:|---:|---:|
| z 13400–14400, 4,360 traces | 16.0% | 13.7% | **5.9%** | 69% | 0.8% |
| z 8000–9000, 4,437 traces, **pass mark fixed first** | 19.3% | 16.1% | **4.8%** | 55% | 0.8% |

- **The second row is the test, and it passed.** The [mark](../src/winding/plans/judge-second.md): at most half the wrong pairs of the published traces, and fewer than the tiles leave. The difference to both is clear of zero.
- **My first version of this test failed.** It gave every point the fit's nearest sheet, and [asked for half](https://github.com/praysimanjuntak/onesheet/blob/main/src/winding/fit_protocol.json) as well. In z 13400–14400 that gave 21.1% as published, 18.5% in tiles and 11.6% in the pieces. It was a bad measure: where the fit runs halfway between two sheets, it calls neighbours different, even 4.0% of the pairs in checked patches. The table counts only pairs more than half a winding apart. I changed that after seeing the first result, so it needed a new window. That one passes by the first measure too: 24.5%, 21.2% and 10.7%.
- **What it throws away deserves it.** I cut the dropped area of 300 traces in z 13400–14400 into tiles of 8 by 8 quads. By the first measure 23% of the pairs in them are wrong. In checked patches, pieces of that size have 6%.

[z 13400–14400](../results/fit-judge-w2.json) · [z 8000–9000](../results/fit-judge-w3.json)

### Does a fit get better?

With the traces, yes, in Villa's default fit far better than without. Whether cutting them first adds anything is open.

I ran Villa's spiral fitter ([5a4388f](https://github.com/ScrollPrize/villa/tree/5a4388f), 30,000 steps) on PHercParis4 z 9900–10900 without human input: umbilicus, outer shell, normals and winding inference. Then with all 4,537 unchecked traces that cross the window, 899 cm² inside it. Then with the same traces cut, 443 cm². Three seeds each. The scores are human annotations no fit saw, as Villa tests them: within 0.45 winding of the right one and 6 voxels of the surface.

| Kept on the right winding, mean of three seeds | No traces | As published | Cut |
|---|---:|---:|---:|
| Points on 35 human arcs | 29.1% | 59.0% | **64.5%** |
| Points on 271 human fibres | 15.7% | **28.4%** | 22.8% |
| Points of 34 human winding annotations | 40.6% | 52.6% | **57.6%** |
| Area of human patches not made from these traces | 14.9% | 50.8% | 50.4% |
| **Mean of the four** | 25.1% | 47.7% | **48.8%** |

- **Unchecked traces are worth adding to a default fit, cut or not.** They nearly double its score. With surface tracks on, see below.
- **Cutting them first: not proven.** The mean is higher in every seed, by 0.9, 0.9 and 1.6 points, and seeds of either setup differ by 0.8 at most. That passes the [rule published before the first fit](https://github.com/praysimanjuntak/onesheet/blob/75f5052ccad440f1a581ac0352b203e56eac52c6/src/winding/fit_protocol.json), but the rule only looks at seeds. When whole annotations are drawn again, the mean of arcs, fibres and winding annotations gains between −3.1 and +6.3 points (95%). An earlier version of this page called that "a bit better".
- **Fibres clearly lose**, 5.7 points (95% −7.4 to −3.9). Half the area is gone, and they need it.
- **The place of the cuts matters.** Cut every 32 rows and columns instead, the same traces score 44.1%, below leaving them alone. Against these tiles OneSheet's cuts gain 6.9 points on the three kinds of annotation (95% +1.2 to +12.6). That is one seed.
- **One window of one scroll, and the fitter's default inputs.**

**In a fit with surface tracks, [keep every track](https://github.com/praysimanjuntak/onesheet/blob/main/docs/unwrapping.md#surface-tracks-in-a-spiral-fit) first.** In this window such a fit reaches 61.6% without any trace. In the first of three seeds the cut traces took it to 63.2% and the uncut ones to 60.8%, too close to call. At Villa's default radius the uncut ones pulled it down to 43.3%, because they silenced 62% of the track points. That is one seed too, but no close call: 19 points on the three kinds of annotation (95% 12 to 25).

[Every fit and score](https://github.com/praysimanjuntak/onesheet/blob/main/results/fit-scores.json)

## Find sheet switches

**PHercParis4 only.** Volume 20260411134726, level 2 (9.6 µm), 20-voxel grid pitch. Download the [kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.16.0/onesheet-switches.zip). With Python 3.13 and uv:

~~~bash
uv run --frozen switches.py auto_grown_20260420215809610_region_000 review
~~~

Pass a public patch ID or your own tifxyz folder, or several at once, then a new output folder. It reads only the parts of the public Lasagna normals and sheet density that your mesh touches. Two small patches took 50 seconds on a busy laptop. No CT, model or GPU.

- `<mesh>.points.json` opens in VC3D as points, strongest first. Each point is its own collection, so a fitter cannot mistake them for one winding.
- `alarms-strict.json` is the default list. `alarms-review.json` adds weaker markers. Both load in the [SwitchBench scorer](https://github.com/colinrobinson-labs/scroll-audits).
- `checked` in the printed table is the share of the mesh it could judge. It stays silent where the normals disagree with the mesh, where normals or density are missing, across holes, and within three vertices of the mesh border. Under 50% the mesh gets **no verdict** and is left out of the lists. That usually means the wrong scroll or bad normals.

**A marker is a place to look**, and [many are not real jumps](#how-many-markers-are-real). Nothing is moved or cut.

![Twelve CT cuts: three jumps each of the abrupt, gradual, missed and counted-as-false kind](../results/switches-all.jpg)

These twelve were drawn at random from SwitchBench's 162 added meshes, with the benchmark's own seed.

### How well it finds switches

![Switches found and false alarms for six detectors](../results/step.png)

| On the 162 added meshes | Switches found, of 156 | Gradual ones, of 93 | False alarms | Per 100 mm | All markers |
|---|---:|---:|---:|---:|---:|
| v0.11 | 50 | 11 | 32 | 0.38 | 1,251 |
| v0.15 strict | 77 | 32 | 42 | 0.49 | 1,643 |
| **v0.16 strict** | **77** | **32** | **35** | **0.41** | **1,348** |
| v0.15 review | 88 | 43 | 56 | 0.66 | 2,041 |
| **v0.16 review** | **88** | **43** | **50** | **0.59** | **1,740** |

v0.16 strict finds 17.3 points more of the switches than v0.11 (95% patch interval 10.1 to 24.8). On all 237 meshes it finds 113 of 213 at 0.32 per 100 mm, against 71 for v0.11 at the same rate, but that includes the 75 meshes used for tuning. [v0.16 results](../results/trust.json) · [v0.15 results](../results/step.json)

**How it decides.** A jump counts if the mesh **stays** at its new height for three vertices instead of coming back. Height is measured along the Lasagna normals. The same jump counts for more where sheets are packed closer, because most gradual switches are only about seven voxels high.

**New in v0.16.** It stays silent where more than a quarter of the 15 × 15 vertices around a point have normals leaning over 14° from the mesh. A switch bends the mesh for a few vertices. A wider lean means the normals are wrong there, and a steady lean adds up like a jump. It still judges 96% of the vertices on these meshes.

**What was fixed first.** I tuned on SwitchBench's 75 v0 meshes, then published each version's rule and pass mark before scoring it on the 162 added ones: [v0.15](https://github.com/praysimanjuntak/onesheet/blob/57721b6be27728b53195dde74082c1cd69c91528/src/winding/step_protocol.json), [v0.16](https://github.com/praysimanjuntak/onesheet/blob/58714874b9bef48124207f51c48f1f6230901aca/src/winding/trust_protocol.json). The added meshes are public, and v0.16 is a second look at them. So these are fixed tests, not blind ones.

- **Sheet density is what helps.** In the v0.15 test, mean recall over 0.2–0.8 false alarms per 100 mm was 0.437, against 0.309 for v0.11. Without density it falls to 0.287. One density for the whole mesh reaches 0.414, which this test cannot separate from 0.437.
- **Review is worse in tight areas.** With v0.15, where sheets are under 12 voxels apart, it raised twice as many false alarms as v0.11 (0.64 against 0.32 per 100 mm). Strict did not (0.21 against 0.27).
- **Reviewed surface.** On 587 cm² of human-reviewed bands v0.11 raised 416 markers, v0.15 [271](../results/step-bands.json) and v0.16 195. The bands helped choose v0.16's rule, so 195 is not a test result.
- The scorer ignores markers that sit only near a switch its author rejected: 267 of the 1,348 strict markers, against 209 of 1,251 for v0.11.

The answer key and scorer are [Colin Mark Robinson's](https://github.com/colinrobinson-labs/scroll-audits).

### Blind test on new traces

**Failed.** Colin Mark Robinson's key covers the first 10,000 traces of a random order. With v0.16 frozen and the [pass mark published](https://github.com/praysimanjuntak/onesheet/blob/379560ebb7aaad85bea28f4e1e7b27ecbf7d9a51/src/winding/fresh_protocol.json), I ran his unmodified builder on the next 6,997. 1,747 lie over a reviewed mesh, and 139 of those have a confirmed switch or a confirmed clean stretch. Nobody had scored them before.

| 139 new traces | Switches found, of 120 | False alarms | Per 100 mm |
|---|---:|---:|---:|
| v0.11 | 43 | 50 | 0.82 |
| v0.15 strict | 68 | 97 | 1.59 |
| **v0.16 strict** | **67** | **100** | **1.64** |
| v0.16 review | 75 | 138 | 2.26 |

- **It still finds far more than v0.11:** 20 points of the switches (95% interval 12.3 to 28.4). The pass mark asked for that, and it held.
- **It raises too many false alarms.** I had allowed 0.6 per 100 mm. v0.11 also raised twice as many as on the older traces, so these traces are harder, but that does not rescue the result. Two of the 139 hold 60 of the 100. Without them it is still 0.69.
- **v0.16's new rule did not help here.** v0.15 raised 97 false alarms without it, v0.16 raised 100.
- On the 77 traces more than 100 voxels from every tuning mesh it found 48 of 74, at 1.16 per 100 mm.

**Score your own detector on them.** The [answer key](../results/fresh-key.json) works with [his kit](https://github.com/colinrobinson-labs/scroll-audits/tree/4f515ff54de76a2aab5c4f7b3eebe9fb144966f0/tools/switchbench_kit):

~~~bash
python -m tools.switchbench_kit fetch --corpus fresh-key.json --out patches
python -m tools.switchbench_kit score --corpus fresh-key.json --alarms alarms.json --patches-dir patches
~~~

It is no longer blind for v0.16. The reviewed meshes behind it were downloaded on 23 December 2026. On eight of his own traces my run gave his exact labels. [Results](../results/fresh.json) · [our markers](../results/fresh-alarms.json)

### Are the false alarms false?

Not all of them.

![Nine places counted as false alarms where the mesh visibly changes sheet](../results/recheck.jpg)

I mixed CT cuts of all 24 places that count as false alarms on the added meshes with 24 confirmed switches and 24 random clean spots, shuffled them and hid the answers. Two vision models read them separately. [The rules were fixed first](https://github.com/praysimanjuntak/onesheet/blob/38a6d5b704d6eca78454f48056c37130b0d35121/src/winding/recheck_protocol.json).

| Does the mesh change sheet here? | First reader: yes | Second reader: yes | Both |
|---|---:|---:|---:|
| Confirmed switches | 17 of 24 | 16 of 24 | 15 |
| Counted as false alarms | 12 of 24 | 11 of 24 | **9** |
| Random clean spots | 0 of 24 | 0 of 24 | 0 |

SwitchBench checks one row or column of the mesh at a time, and counts a marker as false when a clean line passes within 1 mm. In 23 of the 24 places no clean line crosses the marked edge itself. So the false-alarm rate above is an upper limit.

This is weaker than a person's judgement: the two readers may share blind spots, and the first had already seen three of the places in the gallery above. I have not checked other detectors' false alarms, so this does not widen the gap to them, and the official score does not change. [All 72 pictures](https://github.com/praysimanjuntak/onesheet/tree/main/results/recheck) · [answers and key](../results/recheck.json)

### How many markers are real?

SwitchBench labels only part of each mesh, so it can't say. I drew 30 markers at random from each scroll's list, mixed in 10 random unmarked places per scroll, and had the same two models read them the same way. [The rules were fixed first](https://github.com/praysimanjuntak/onesheet/blob/c041665a6508d663213d936ecd246aabf2818380/src/winding/precision_protocol.json).

| 30 random markers from | Both saw a jump | At least one did | Both said no |
|---|---:|---:|---:|
| PHercParis4 | 6 | 17 | 2 |
| PHerc0139 | 5 | 13 | 14 |
| PHerc1667 | 4 | 11 | 11 |

**All three failed, PHercParis4 too.** I had asked for 12 where both agree. The same models agreed on 15 of 24 confirmed switches, so even a perfect list would get about 19 of 30. At the 30 unmarked places neither ever saw a jump.

On PHercParis4 the rest are mostly places where at least one model could not tell. On the other two scrolls, at least a third are a plain no from both. The second model corrected nine answers before anything was scored, after finding mistakes in its file. [All 120 pictures](https://github.com/praysimanjuntak/onesheet/tree/main/results/precision) · [answers and key](../results/precision.json)

### Other scrolls

**It failed on all three I tried.** Bars fixed first for [PHerc0139](https://github.com/praysimanjuntak/onesheet/blob/58714874b9bef48124207f51c48f1f6230901aca/src/winding/trust_protocol.json) and [PHerc1667](https://github.com/praysimanjuntak/onesheet/blob/6ecf9ee206ee3220c841608af0aeeea794a7a1c4/src/winding/trust_extension.json):

| | PHercParis4 | PHerc0139 | PHerc1667 | Needed |
|---|---:|---:|---:|---:|
| Mesh it could judge | 99.9% | 96% | **64%** | 80% |
| Planted jumps found | 90% | 94% | 78% | 70% |
| Markers per cm² on curated surface | 0.18 | **1.32** | **1.83** | at most 0.92 |

A planted jump is two neighbouring curated windings joined by a ramp two vertices long, so its place is known: 41, 35 and 124 of them. They are easier than real ones. The other two rows are measured on the same windows, or on 16 whole windings for PHerc1667. [PHerc0139 results](../results/planted.json) · [PHerc1667 results](../results/planted-wide.json)

- **It missed a real one.** PHerc0139 winding `w046_20260325` sits on the neighbouring sheet over part of its area. The checker marks 3% of that border, and 15% of the same line on `w045_2026012619`, which mostly stays on its sheet there. [Result](../results/slip-pair.json) Following both meshes 14 grid steps to each side along the same Lasagna normals, w046 climbs 12.2 voxels, practically the whole gap between the two, and w045 1.3. At 22% of the 387 crossings it is the other way round. That is a [check made afterwards](../results/w045-climb.json), and nobody has looked at the CT there. Six steps are too few: the two meshes then look alike.
- **PHerc0332.** v0.15 left 13.1 markers per cm², and a finished spiral fit backed 7% of them. v0.16 leaves 1.6, a third of them backed. I had asked for half. [v0.15 result](../results/held.json)

## Export fitting patches

*This is the v0.12 cut. It keeps more area and leaves more jumps in. For a fit, use [the finer cut](#cut-traces-for-a-spiral-fit).*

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

![Matched XY sections on public CT: one real separation, one missed conflict and one split of a supported interval](../results/pieces-ct.png)

**Read the markers:** A and B are the endpoints used in scoring. In XY they are projections, with signed offsets from the displayed slice. Check the two IDs: equal positive IDs can still be connected around a visible gap; an ID of zero means that endpoint was dropped. All panels show the method before the final conflict screen.

![Ordinary auto-grown regions: CT sections through both measured endpoints, including the only supported interval split in these regions](../results/pieces-ordinary.png)

**Why two sets?** The original XY criteria yielded only large legacy grids. For this additional illustration I excluded those grids, removed the XY depth and border restrictions, and drew one ordinary source then one interval per outcome (seed 2212). The new cross sections pass through A and B and are perpendicular to the local surface. They are not XY slices. The ordinary pools include 195 splits missed by the direct cutoff, 183 misses and just one over-cut, so these three rows do not estimate prevalence. [Exact endpoints, axes and sampling counts](../results/pieces-ordinary.json).

The fitter can sample **anywhere on a connected patch**. An edge cut in a row may leave a path around it. I used Villa's default eroded vertex mask and largest eight-connected quad component, full z range. I grew a wall through weaker links (6 voxels of signed travel) connected to strong ones (16), split at that wall and grew each surviving core back up to three steps without joining it to another core. Components under 16 quads are dropped. Mesh vertices never move. [Algorithm](../src/winding/pieces.py) · [Fixed inputs and outcomes](../src/winding/pieces_protocol.json).

**What was tuned:** the first rule, 8/14, failed its area target (84.1% on SwitchBench's added patches). I used both SwitchBench subsets to select the 6/16 restoration rule. Those 237 sources are development data. I then scored 796 *other* meshes, excluding all event, negative and multi-wrap origins by filename. The comparison cutoff uses the nearest pooled area among integer 8–20, not reference labels. New source IDs do not guarantee spatial separation. All measurements below are **before** the flag filter.

| 796 other meshes | Eligible quads kept | Conflicts blocked / 11,840 | Both ends retained apart | Supported local links kept | Supported whole-patch mass kept |
|---|---:|---:|---:|---:|---:|
| Original | 100% | 0 | 0 | 100% | 100% |
| Cut every 32 rows and columns | 94.57% | 2,902 | 2,900 | 75.67% | 4.50% |
| Direct cutoff 12 | 92.96% | 1,984 | 42 | 98.58% | 95.31% |
| OneSheet 6/16 | 93.30% | 3,290 | 997 | 97.88% | 92.89% |

**Interpretation.** A conflict is blocked if the endpoints no longer share a fitting piece. Of the 3,290 blocked, 2,293 lost at least one endpoint. **8,550 remained joined.** Compared with direct 12, the difference was +11.03 percentage points [6.13, 16.83] for blocking conflicts, −0.70 [−1.75, 0.10] for keeping supported short links (95% source-lineage bootstrap, seed 2212). Seven source lineages improved, seven worsened, four tied on blocked counts. Against tiling, blocking was inconclusive (+3.28 points [−5.39, 14.47]); the advantage was preserving support. The selected mask would block 597 in expectation under a within-mesh, chart and direction label shuffle; 1,875 if each bad interval was relocated anywhere eligible in the same direction on that mesh.

**What the reference can tell us.** Three reviewed charts gave judgements on 753,552 of 6,736,433 candidate intervals (43 of 796 meshes; conflicts on 18 lineages). These are overlapping observations, not independent labels. I projected both ends and their outer neighbours for each eight-edge interval. Locally contiguous ends within 16 chart cells support a link; at least 40 cells contradict it; other cases are unscored. Seven legacy meshes supply 11,410 of 11,840 contradictions. Without those, OneSheet blocks 247/430 vs 62/430, but the interval on the difference spans zero (−10.37 to +67.24 points). Beyond 100 voxels from all 237 SwitchBench meshes: 190/274 vs 69/274 on eight conflict lineages. No mesh met the near-identical-vertex exclusion; that test cannot rule out shared ancestry or regridding. [Results, subsets and controls](../results/pieces-external.json) · [Area and fragmentation](../results/pieces-area.json).

**Beyond short links.** The [whole-patch test](../results/pieces-turns.json) compares continuously unwrapped angles on each source and reference, including legitimate multiple turns. Of 571,161 matched quad-centre observations on 44 sources, estimate conflicting pair mass by exact group counts, weighted by chart-covered input quads. OneSheet removed 46.46% of that mass vs direct 12's 26.07%; only 18.55% vs 0.37% was separated while retaining both ends. For *all* original quads, the chance two draws from a patch still share a piece falls to 82.08% vs 86.59%. No fit was retrained.

**Existing Vesuvius inputs:** [Fiber and winding-ray results](../results/pieces-inputs.json). On the team's explicitly framed evaluation fibers, 16/18 matched intervals survived vs 17/18 for direct 12. With all 645 files using the documented level-0 convention, 1,063/1,245 survived vs 1,083. This counts patch–interval matches, not distinct fibers. Separately, I sampled up to 32 per class, patch and chart for a local comparison to published winding-model crossings. Of 1,873 with ray support, OneSheet kept 1,397/1,405 supported and still joined 340/468 conflicting links. At a matched supported count a maximum-ray-step proxy joined 419 conflicts. Its fixed half-turn rule joined 336 and kept 1,306. This is a local proxy, **not** a comparison to a full trained spiral. [Criteria and sampling](../src/winding/input_checks.json).

**Screening after scoring.** I flagged 60 of the 1,628 external pieces for joining a conflicting interval or exhibiting mixed winding offsets. They contain **2,183,972 of 3,399,911 retained quads**; a flagged piece is not wrong everywhere. Withholding them leaves 1,215,939 quads: only 33.4% of raw eligible area, mostly unreviewed. The shortlist is smaller again: 34 pieces / 59,608 quads, not 93% verified coverage. I also withheld development pieces still joining confirmed transitions or four-step flanks. [Outcomes](../results/pieces-review.json) · [XY section coordinates and sample checksums](../results/pieces-ct.json). Surface and XY images use open-data CT sampled on the source grid, one seeded site per outcome, not a claim that every point shown is correct. Data: Vesuvius Challenge, EduceLab-Scrolls; [attribution and licenses](../LICENSE).

**A newer cutter failed its test.** I let v0.15's jumps drive the cuts, with [seven conditions fixed first](https://github.com/praysimanjuntak/onesheet/blob/8aedc643f07cc6b809f3a37089169ee9732fb6eb/src/winding/split_protocol.json). On the same 796 meshes it broke more bad links (4,205 against 3,290) and kept both sides of more of them (2,225 against 997). But whole patches kept less of their good surface, 87.5% against 92.9%. It failed two of the seven, so the v0.12 pieces stay. [Full results](../results/split-external.json)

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

**Do not override a good full fit.** I also evaluated the two published [FR20 transforms](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/fr20/), without retraining. Using CT first *increased* errors from [38 to 40](../results/forks-fr20-s1.json) and [35 to 39](../results/forks-fr20-s2.json) on 879 forks. On the same 596 forks CT chose, the fits made 19 and 17 errors vs CT's 21. Selecting their own 596 highest-margin decisions, each made just 8 errors. These are fork decisions, not a change to the overall fit score.

## Winding evidence and limits

![Natural switch comparisons, including false alarms and exact cuts](../results/slip.png)

**Natural switches.** All 237 PHercParis4 input meshes matched [Colin Mark Robinson's SwitchBench-natural v1](https://github.com/colinrobinson-labs/scroll-audits/tree/4f515ff54de76a2aab5c4f7b3eebe9fb144966f0). I re-scored the published [sheetfit frozen alarms](https://github.com/mstege/sheetfit/tree/71e7d31fa714a8119192948318ae5bdae11d989d/results/switchbench) and tifxyz-doctor any-cue alarms with the same kit. No confirmed event or reference surface enters the detector. Lasagna training overlap is unknown. The answer key is not all human-verified; one reviewer agreed with 10 of 12 callable positive examples.

- The [primary test](../results/slip.json) caught 184/213 events, but 7.81 false alarms per 100 mm failed the target. After seeing aggregate scores I [calibrated](../results/slip-followup.json) on **v0 false alarms only**, choosing the smallest tested cutoff from 16 upwards matching or beating doctor's count. The added subset wasn't used to choose 19 but isn't a blind test.
- [At 19](../results/sheetfit.json), all 213 events: 76 vs sheetfit's 54, false alarms/100 mm 0.353 vs 0.420. Abrupt: 59/89 vs 31/89. Gradual: **17/122 vs 22/122**. On the added patches the paired recall difference was +10.90 points (95% patch bootstrap +2.60 to +19.23); the false-alarm difference was −0.117 per 100 mm (−0.437 to +0.169). Ordering the alarms by XYZ or shuffling ten times did not change OneSheet's 58 pooled false alarms. [Three reviewed bands](../results/slip-bands.json) gave 416 alarms over 587.45 cm². Counting every one against the detector projects to **1.42 per 100 mm** in a 2 mm corridor, worse than on the benchmark's clean runs. Different population and denominator.
- **Independently rescored.** From the released alarms, [Colin Mark Robinson reproduced](https://discord.com/channels/1079907749569237093/1554859912062836807/1584926796506206293) 76/213 at 0.353 and 50/156 on the added patches. His [leaderboard](https://colinrobinson-labs.github.io/scroll-audits/leaderboard/) lists it as tuned.
- **Running [sheet-guard v0.2.0](https://github.com/archie-fox/sheet-guard/releases/tag/v0.2.0) as well was no better than loosening OneSheet.** Both find 51 of the same switches. OneSheet alone adds 25 and Archie Fox's CT + geometry detector adds 14, 10 of them gradual. Together they reach 90/213 with 112 false alarms. OneSheet loosened to a cutoff of 17.4 also reaches 90/213, with 106. Both miss 123, of which 95 are gradual. [Comparison fixed in advance](https://github.com/praysimanjuntak/onesheet/blob/fc1f328ee430599c2ef6c56180241035e1b1b2ff/src/winding/union_protocol.json) · [all counts](../results/union.json).
- A 1 mm hit does not guarantee a safe cut. At 19, 267/1,159 indicated transitions were actually cut. At least one transition was cut in 56/213 events, all transitions in just 8. Two of 1,261 clean runs split. The other runs preserved 16.38 m of 16.41 m. We haven't established an improvement in a whole spiral fit.
- [Placement control](../results/cut-control.json), post hoc: 11,642 cuts among 3,533,936 available edges. Scattering exactly as many cuts at random within each patch, grid direction and 16×16 tile gives an expected 38.85 interrupted switch transitions and 7.51 split clean runs, vs 267 and 2 observed. On the added subset it is 17.63 vs 126 interrupted transitions. These are overlapping intervals, not independent examples.

**Endpoint choice.** The [fixed CT rule](../src/winding/bridge_protocol.json) estimates a normal at each end of a short gap from the local 3D image gradients, aligns their signs and tests motion across the sheet. On [Paris4](../results/bridge.json) it retained 4,755/5,257 eligible same-winding links and accepted 0/1,495 eligible one-winding steps, including 0/471 under 15 voxels. These are mostly along-sheet vs across-sheet examples, not independent tests of arbitrary links. No 99% precision claim.

![Selected real PHerc0332 continuations, including a wrong choice](../results/forks.png)

[PHerc0332](../results/forks.json): two almost equally distant choices at each of 879 anchors from 51 hand-traced lines. One continuation follows the line and the other sits on its next turn. CT made 21 errors among 596 decisions and abstained 283 times. In a [post-hoc equal-coverage comparison](../results/fork-budget.json), using CT when unambiguous and otherwise keeping the original call changed 107 errors to 60 on 853 decisions for the windcon ray proxy and 118 to 66 on 869 for the WSM hybrid proxy. This also introduced 8 and 11 new errors respectively. These are local interpolations of published ray stores, **not** new neural inferences, winding-count fits or sheet-reading scores.

**Do not override a good full fit.** I also evaluated the two published [FR20 transforms](https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/fr20/), without retraining. Using CT first *increased* errors from [38 to 40](../results/forks-fr20-s1.json) and [35 to 39](../results/forks-fr20-s2.json) on 879 forks.

[Same-fiber transfer](../results/transfer-forks.json) gave 4 errors in 48 decisions (81 opportunities) on PHerc1451, 3 in 168 (212 opportunities) on PHerc0139. Only 10 and 32 fibers contributed. [Between different fibers](../results/branches.json) the gate rejected 49 of 50 eligible ordinary branch links. It is unsuitable there. On [native 0846B](../results/seam.json) a separate reciprocal matching test accepted 189,815/329,914 nearby pairs. The z11 cut has a median 11.92-voxel jump along the normal at 58 measurable crossings. The nearest WSM cell centres show only 0.09 voxels median normal travel at 102 crossings. Neither surface establishes which side is correct. Untraced locations are unknown, not blank.

**Why not recover more training ink?** [All 27 PhaseSnap grids](../results/frontier.csv) had ~34.99 cm² of dropped supervision. Even if every eligible location were recoverable, accepting three of four corners and no switched ones could add at most 4.73 cm² by the supervision-sampled bound. Allowing two or three raises that to 8.90 cm², still below 12. No new 3D ink training labels were made from those holes.


<details><summary>Recreate the studies from a checkout</summary>

Use `uv run --frozen run.py NAME.py` in the repository. The archive commands above run directly inside extracted kits; don't run the expensive source builds just to try an export. The protocols and input checksums live in [src/winding](../src/winding/). Sources: [team spiral datasets](https://dl.ash2txt.org/datasets/spiral_datasets/), [terms](https://dl.ash2txt.org/LICENSE.txt), [open-data CT](https://scrollprize.org/data), [PhaseSnap](https://huggingface.co/datasets/domenicor046/phasesnap). Some regeneration commands stream several GB. Do not commit the downloaded inputs.

1. `frontier.py` and `seam.py` run the [coverage](../results/frontier.json) and [seam](../results/seam-review.csv) studies independently. The first uses the same 4× centre sampling as PhaseSnap's coverage report, with an upper allowance for hygiene and rounding, not exact accepted placement voxels. On the second, the seam was located after looking at the geometry. Untraced Koenders/WSM points aren't negative examples. WSM and z11 are not independent expert readings.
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

![Three real CT surface crops and matched XY sections, stock Villa vs OneSheet](../results/spiral.png)

Reproduce in the extracted ZIP: `uv run --frozen --extra train --with pyro-ppl --with einops spiral_bench.py` (all six fits, plus published scores and 51 reference lines). Raw arrays stay local. Expect minor floating-point differences across hosts. Run the focused tests with `uv run --frozen --extra train --with pyro-ppl --with einops --with pytest python -m pytest -q test_fast_spiral.py test_spiral_bench.py test_spiral_direction.py`. To regenerate the illustration from the full source checkout, use the pinned Villa path as above and run `uv run --frozen --extra train --with pyro-ppl --with einops run.py spiral_panel.py` after the benchmark. Credit: Vesuvius Challenge, Villa contributors, David Josey and the hand tracers. Code MIT; no weights, scan blocks or scoring lines redistributed.
