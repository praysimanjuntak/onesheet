# OneSheet

**OneSheet helps you unwrap on the right sheet and train on the right papyrus.**

- **Start a spiral fit without checked patches,** with two commands. The tracks they need exist for 26 scrolls, nine of the 13 prize scrolls among them, and runs on 11 are documented here. In PHerc. 139 such a fit lands on the sheet whose title the team had read.
- **Follow a sheet from one point,** also where it touches the next one.
- **Sort out unchecked traces.** A health for each of 40,782, and a cutter for those that jump to another sheet.
- **Keep your surface tracks.** A default in Villa's spiral fitter spoils them, one setting gives most of it back.
- **Train and read ink on the right spot.** Labels put back where they belong, and a test of which ink reader to trust on your scroll.

Everything uses public data, and the tools run on a laptop. Tests that failed are listed next to the ones that passed.

[Unwrapping](#unwrapping) · [Ink](#ink) · [All releases](docs/releases.md) · [Run from source](docs/reproduce.md)

## Unwrapping

A trace that slips onto the next sheet still looks smooth. A spiral fit built on it, or ink read from it, then mixes two layers of text.

### Fit a scroll whose patches nobody has checked

Villa's tutorial [recommends only patches that people have checked](https://scrollprize.org/tutorial_spiral). Of the 26 scrolls in the team's [spiral datasets](https://dl.ash2txt.org/datasets/spiral_datasets/), only PHercParis4 comes with such a set. **You can start without one.** These two commands make the input for the fit, without a person and without a graphics card. You only need [uv](https://docs.astral.sh/uv/). (The fit itself needs a graphics card, a middle line, an outer shell and normals.)

~~~bash
SRC=https://raw.githubusercontent.com/praysimanjuntak/onesheet/v0.22.1/src/winding
uv run $SRC/grow_patches.py PHerc0139 5000 6000 out --count 10000
uv run $SRC/link_windings.py out
~~~

The second command stops if `out/linked` is already there. Move it away before you run it again.

1. **Grow.** Fetches the team's surface tracks for your slices and grows patches with Villa's own tool.
2. **Check and link.** Counts the windings of the scroll with [Matt Watts' lattice-unroll](https://github.com/mrwatts88/lattice-unroll). Patches that lie on two sheets are left out. For the others the fitter learns how many windings lie between them. If your scroll has an umbilicus, add `--axis umbilicus.json`, in the voxels of the tracks. Without one the tool looks for the middle itself, and on some scrolls it [misses it](docs/unwrapping.md#two-commands): on PHerc0813 and PHerc0826, and in three of my nine ready sets, PHerc0846A, PHerc0009B and PHerc0500P2. Then the winding numbers can be wrong. Since v0.22.1 it says so.

**This is what the team asks for.** Relative winding annotations "seem to have a great impact on the spiral fit", they write in their [open problems](https://scrollprize.org/2026_open_problems), and "automating these procedures will boost scalability by a great extent". `link_windings.py` makes them without a person. Next to [their list](https://scrollprize.org/open_problems/winding_annotations) for a good source of winding constraints:

| They ask for | Measured here |
|---|---|
| Accurate, or with a way to measure its confidence | Between kept patches the winding number is right for 92.8% (PHerc0332) and 97.0% (PHerc0139) of the pairs, by hand-traced fibres. Two long fibres hold four fifths of these pairs, the mean of the fibres is 77% and 78%. Every patch comes with the share of it that agrees on one winding |
| Fast enough for whole scrolls | 5,000 patches in 1,000 slices take 24 to 43 minutes from start to finish on a desktop processor, on five scrolls. The sets scored below are three to five times as large |
| Easy to verify | The patches are tifxyz folders, the winding steps point collections, both in VC3D's own formats |
| General enough for a global fit | Both go straight into Villa's spiral fit, see below |

**It lands on a sheet with known text.** PHerc. 139 is Philodemus, *On Gods*, Book 8. The team read that title on a surface people had traced. In a spiral fit from these two commands 93.2% of that surface lies on a single winding, and in the median the two are 12 µm apart. No patch, winding mark or middle line in that fit was made by a person.

![The title of PHerc. 139 twice, read by the same reader. On the surface traced by people and on the one from the spiral fit stands the same line of large letters](results/title.jpg)

*Περὶ θεῶν, η: On Gods, 8. Below is the fit's own mesh, only flattened. The picture shows that both are the same sheet. It is no test of reading: Domenico Russo's [Reader V5](https://github.com/DomRusso2/reader-v5) has [very probably learned from this title](docs/unwrapping.md#does-it-find-real-text). The rules were [fixed before the test](src/winding/plans/title-test.md).*

**Grown patches, checked and linked, beat checked ones where both exist.** That is PHercParis4, where people also marked the right sheets. No fit saw these marks. A point counts if the fit has it on the right sheet and within 58 µm. The score is the mean of three kinds of marks: arcs along a sheet, fibres, and marks that count windings:

| Score on people's hidden points | z 9900–10900 | z 13400–14400 | z 8000–9000 |
|---|---:|---:|---:|
| No patches, only [what every fit gets](https://scrollprize.org/tutorial_spiral#what-goes-in): the team's winding inference and normals, a middle line and an outer shell | 28.5% | 29.2% | 41.7% |
| The team's newest automatic traces, its [fibre strips](docs/unwrapping.md#against-the-teams-own-fibre-strips) without the overlapping ones, in place of patches | 51.7% | 59.7% | 63.7% |
| Patches people checked | 55.5% | 73.9% | 74.8% |
| Grown patches | 56.8% | 70.5% | 70.2% |
| **Grown patches, checked and linked** | **65.7%** | **79.7%** | **78.0%** |
| The same, plus samvsn's [sheetvote](https://github.com/samvsnvsn/sheetvote) patches, all numbered by [sheetwalk](docs/unwrapping.md#finished-windings-instead-of-a-count) | 71.2% | 82.8% | 79.8% |
| The same with the team's strips as well, [samvsn's fits](https://github.com/samvsnvsn/sheetvote/blob/main/docs/SPIRAL.md) | 73.0% | 84.0% | 80.0% |

**The grown patches in this table are not from the command above.** They began at random starts among the longest tenth of the tracks, before `grow_patches.py` existed. The command starts from the longest 5%, spread over the region. Its own patches have been fitted at the title of PHerc. 139, in PHercParis4 not yet. Check, count and links are those of the second command.

**Counted point by point the team's strips lead.** Over 90% of the points lie on fibres, and on fibres the strips are better: 48, 55 and 57% against 36, 53 and 47%. If every point counts once, they are 5.6 points ahead on average (95% interval 3.6 to 7.5). Against checked patches the linked ones stay ahead that way too, by 4.9 points (3.3 to 6.4). [By kind of mark](docs/unwrapping.md#against-the-teams-own-fibre-strips)

![The same place of PHercParis4 in three spiral fits, in a cut across the scroll and on the sheet. The fit from hand-checked patches has 50 of 239 marked points on the wrong sheet and cuts through a bundle of sheets, the one from the team's fibre strips has 2, the one from OneSheet and sheetvote patches none](results/side-by-side.jpg)

*The same place in three fits: the square with the most human points in the first region. Left, the sheets of each fit in blue. The points were placed by people and hidden from the fits, green where the fit has them on the right sheet, a red cross where not. Right, 29 × 8.6 mm of the scan on the yellow sheet, and below it the same sheet cut in that slice. In the frame, the fit from hand-checked patches cuts through a bundle of other sheets. A fit gives a smooth surface near its sheet, not pressed onto it, so what counts is the sheet it is nearest to.*

| Marked points on the wrong sheet | This square | The whole slice |
|---|---:|---:|
| Fit from the team's fibre strips | 2 of 239 | 21 of 712 |
| Fit from hand-checked patches | 50 of 239 | 147 of 712 |
| **Fit from OneSheet and sheetvote patches** | **0 of 239** | **2 of 712** |

Here a point only has to be nearest to the right sheet. The score above also asks for 58 µm, and there the strips fall far behind. **One place proves little:** where such marks lie densest in the other slice of this region, OneSheet's patches have 11 of 149 points wrong and the checked patches 4. The third fit also has samvsn's patches in it. [In a second place](docs/unwrapping.md#the-same-place-in-several-fits) you see the fit from OneSheet's patches alone, and there none of the fits has a point on the wrong sheet.

**You already have checked patches?** Give the fitter the winding steps for them too. That adds 6.7 points on average (95% interval 4.6 to 9.1): 66.7%, 77.6% and 79.9% in the three regions. It is no better than grown patches with the same steps, which need no checked patch at all. [How, and what failed](docs/unwrapping.md#evidence-from-fits)

**Somebody else repeated this test.** samvsn, who makes the patches of [sheetvote](https://github.com/samvsnvsn/sheetvote), fitted the checked patches and no patches again and lands within 2.4 points of these numbers. In a prize scroll, PHerc0800, he fitted patches that these tools grew and checked, with his own count of the windings and the team's middle line: 75.9% of the area of hidden patches lies on one winding of the fit, against 34.7% without patches. That is the last of the four inputs he tried there. [sheetstack](https://github.com/brilliantnodes/sheetstack) reaches 85.2%, his own patches 85.9%, and 87.8% numbered by the finished windings of [sheetwalk](https://github.com/musicowololo-source/sheetwalk). On PHercParis4 his patches reach 76.5% that way, in the mean of the three regions, OneSheet's linked patches 74.5%. His best fit takes both sets and the team's strips: 79.0%, the highest I know of. Without OneSheet's patches it is 77.8%, and by his own rule that is no clear difference. sheetstack offers finished input for 22 scrolls and sheetwalk windings for 21, so look there too. [His numbers next to mine](docs/unwrapping.md#somebody-else-repeated-the-test)

**On PHerc0332, which the team fits itself, the gain is small.** Added to [my fit without checked patches](https://github.com/praysimanjuntak/windcon/releases/tag/annotation-free-0332), patches and count from these tools bring 58.0% instead of 55.7% of the points on 51 hand-traced lines within a quarter of a winding, and half as many jumps. Within half a winding the gain could be chance. On PHerc0139 the count made no difference between neighbouring windings, and over all distances the fit without it agreed better with AndreasHad's unrolling (59.7% against 54.0% of the pairs). [Both fits, and what failed](docs/unwrapping.md#evidence-from-fits)

**People agree with the numbers.** The team traced fibres by hand in two scrolls. After every turn along one, our winding number has to be one higher. Between patches that pass the check it is right for 92.8% of the pairs in PHerc0332 and 97.0% in PHerc0139. With a patch that the check leaves out it is 69.6% and 77.9%. Two long fibres hold four fifths of the pairs; the mean of the fibres is 77% and 78%. On PHerc0332 the team's own fit, which learned from such fibres, [still counts better](docs/unwrapping.md#do-the-winding-numbers-agree-with-people) than this automatic count: 90.7% against 85.5% on 51 hand-traced lines.

![Left a cut through PHerc0332 with a fibre that goes round almost nine times, coloured by our winding number. Right the number climbs one step with every turn, there and in PHerc0139](results/fibres.png)

**The check needs no truth, and it works.** On PHerc0332 the grown patches have 14.4% wrong pairs by the team's own fit. In the ones it keeps it is 9.2%, in the ones it drops 27.9%. On PHerc0139, by AndreasHad's unrolling, it is 2.6% against 27.5%. On [67 surfaces from another tracker](docs/unwrapping.md#how-clean-are-the-patches) it misses some that drift off slowly.

[Commands, evidence and limits](docs/unwrapping.md#a-spiral-fit-without-checked-patches)

### Follow one sheet from a point

Where two sheets touch, traces climb over to the neighbour. Point at the papyrus and get the sheet around that point, 4.4 mm across, read straight from the CT. No surface prediction, no trained model, no graphics card. It reads every scan of the open data, since v0.22.1 the packed ones (`.vcd3d.zarr`) too, and was tested on 2.4 and 9.4 µm ones:

~~~bash
SRC=https://raw.githubusercontent.com/praysimanjuntak/onesheet/v0.22.1/src/winding
uv run $SRC/follow_sheet.py https://…/some-scan.zarr out X Y Z
~~~

![Two places in PHerc1451 where two unrollings part. From the common point the surface follows the papyrus to the mark that was also chosen by eye](results/referee.jpg)

**It gives a hint which of two traces is right, but it is no referee.** In PHerc1451 the unrollings of AndreasHad and Abd Elilah part at many places. At eleven of them AndreasHad could decide by eye which one stays on the sheet. follow_sheet.py gives the same answer at 9, and never the opposite. At 100 more places in PHerc0139, which hand-traced fibres decide, it is right at 54 of 62 answers. At 78 places that Abd Elilah chose this [did not repeat](docs/unwrapping.md#a-referee-between-two-unrollings): 28 of 51, and with the start exactly on the sheet 42 of 55.

**In a [blind test](docs/unwrapping.md#a-blind-test-by-somebody-else) it stayed on longest.** AndreasHad picked twelve places in PHerc0139 where touching sheets throw his own unrolling off, and judged by fibres that people had traced. The median way until a surface is off: 1.45 mm for follow_sheet.py, 0.63 mm for AnonymousCat's CT tracer, 0.50 mm for his own. On [40 more walks](docs/unwrapping.md#forty-walks-that-anonymouscat-drew), which AnonymousCat had drawn for his own tracer, it lasted longer again: 1.49 against 1.03 mm.

**Since 28 December there is a tool that follows farther:** Kevin's [Spiral CT](https://github.com/iamwangxi/spiral-ct-init). He ran both on the same CT from all 174 starting points that I had published. His surface stays on the fibre for 2 mm in 117 of 348 directions, mine in 68, and his takes 4 seconds where mine takes 75. With its own settings it reaches 142. Try his first.

It still climbs over where the papyrus is pressed hard, and it cannot tell when it does. [How it works, more tests and limits](docs/unwrapping.md#follow-one-sheet-from-a-point)

### Pick the healthy ones out of 40,782 unchecked traces

The PHercParis4 dataset holds 40,782 auto-grown traces that nobody has checked. **[This list](https://github.com/praysimanjuntak/onesheet/releases/download/v0.19.0/trace-health.csv) gives each one a health from 0 to 1:** the share of it that OneSheet's cutter would keep. 13,300 of them score 0.8 or more, together 4,844 cm².

![Percent of point pairs on different sheets by health, falling evenly from about 40 to 5](results/health.png)

How often do two points of one trace lie on different sheets?

| Judge | All traces | Health 0.8 or more | Below 0.5 |
|---|---:|---:|---:|
| Reviewed surfaces, 43 traces | 8.1% | **0.3%** | 15.3% |
| A spiral fit that never saw them, z 13400–14400, 4,360 traces | 16.0% | **5.8%** | 32.3% |
| The same in z 8000–9000, 4,437 traces, **pass mark fixed first** | 19.3% | **5.6%** | 28.4% |

**People agree.** Of 1,610 auto-grown traces that people checked and kept, 86% are healthy by this number. Of the unchecked ones it is 33%.

Put the healthy ones in a folder of their own, to fit them whole or to review them first:

~~~bash
curl -LO https://github.com/praysimanjuntak/onesheet/releases/download/v0.19.0/trace-health.csv
mkdir healthy
awk -F, 'NR > 1 && $2 >= 0.8 {print $1}' trace-health.csv | while read t; do ln -s "$PWD/unverified_patches/$t" healthy/; done
~~~

**Traces of your own?** The winding count checks them on any scroll with surface tracks, with [two commands](docs/unwrapping.md#check-the-traces-you-already-have). Healthy ones that also pass it have 3.7% and 3.2% wrong pairs in the last two test regions, down from 5.8% and 6.0% for healthy ones alone and 16.0% and 19.3% for all.

By the fits' judgement three in ten healthy traces still have more than 5% wrong pairs. [How it was tested, and its limits](docs/unwrapping.md#which-unchecked-traces-are-healthy)

### Cut a trace into pieces that stay on one sheet

![One traced surface before and after the cut, with CT sections showing it step to the next sheet](results/cut.jpg)

Get the [kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.19.0/onesheet-clean.zip) and run it with [uv](https://docs.astral.sh/uv/) on your own trace or a public one:

~~~bash
uv run --frozen clean_mesh.py auto_grown_20260421165403705_region_002 pieces
~~~

You get tifxyz pieces the spiral fitter can read, and the trace's health, printed as `kept`. No vertex moves. It works on PHercParis4 and PHerc0139, without a GPU. All 40,782 unchecked traces are [already cut](docs/unwrapping.md#every-unchecked-trace-already-cut). [Options](docs/unwrapping.md#cut-traces-for-a-spiral-fit)

How often do two points of one piece lie on different sheets? Every such pair pulls a spiral fit the wrong way:

| | As published | Cut every 32 rows and columns | OneSheet | Area kept |
|---|---:|---:|---:|---:|
| PHercParis4, 796 unchecked traces | 8.1% | 3.9% | **1.2%** | 66% |
| PHerc0139, 37 published windings | 30.5% | 16.6% | **5.5%** | 60% |
| PHerc0139, a trace by [Rotem Ash](https://discord.com/channels/1079907749569237093/1108134343295127592/1585303842168381543) | 40.5% | 21.1% | **1.5%** | 67% |

![Two published windings of PHerc0139 with OneSheet's cuts. Nearly every piece has one colour, also the island that lies on the neighbouring sheet](results/wraps.jpg)

*Two published windings. Colours: the sheet each point lies on, by AndreasHad's [unrolling of the whole scroll](https://github.com/AndreasHad04/pherc139-unrolled), which was made without any trace. Black: OneSheet's pieces, cut without knowing his numbers. Pale: cut away.*

Nothing was tuned on PHerc0139. His unrolling can slip too, but that counts against every column alike. On PHercParis4 the judge is the reviewed surface, and it is the third recipe I tried there. OneSheet drops a third or more of the area and misses jumps that climb slowly. [Evidence, limits and other scrolls](docs/unwrapping.md#how-clean-are-the-pieces)

**Whether a spiral fit gets better is still open.** Without any trace, Villa's default fit of PHercParis4 z 9900–10900 keeps 25% of the human annotations it never saw on the right winding. With the 4,537 unchecked traces that cross that window it keeps 48%, and 49% when they are cut first. Cutting is ahead in each of three seeds, but its gain could be chance: between −3 and +6 points when the annotations are drawn again. Hand-traced fibres clearly lose, from 28% to 23%, because half the area is gone. Plain tiles do worse than OneSheet's cuts (44%). [Every score](docs/unwrapping.md#does-a-fit-get-better)

### If a spiral fit uses surface tracks, keep all of them

Surface tracks are thin lines drawn automatically along the predicted sheets. Villa's spiral fitter leaves them out by default. Switch them on, and it throws away every track point within 16 voxels of a patch. **That rule did harm in both places I tested.** It became the default [in July](https://github.com/ScrollPrize/villa/pull/1204). Five weeks later Villa [switched tracks off for everyone](https://github.com/ScrollPrize/villa/pull/1651) as "no longer useful". Keeping every track scored 11 and 13 points higher (95% intervals: 6 to 16 and 5 to 21). I have [reported it to the team](https://github.com/ScrollPrize/villa/issues/3174):

| Score on people's hidden points, PHercParis4 | z 9900–10900 | z 13400–14400 |
|---|---:|---:|
| No tracks, Villa's default | 55.5% | **73.8%** |
| Tracks with the 16-voxel rule | 54.1% | 50.6% |
| Every track kept | **65.3%** | 63.8% |

**Tracks are still no free win.** In the first window they beat the fit without tracks by 10 points. In the second they lost by 10: that fit was already good, and the tracks squeezed in windings that do not exist. So try your region with and without them:

~~~json
{"input_use_tracks": true, "track_exclusion_radius": 0}
~~~

All fits have the same checked patches, and none saw these human points. Three seeds in the first window, one in the second (the table further up has two there, 73.9%). [Evidence, costs and limits](docs/unwrapping.md#surface-tracks-in-a-spiral-fit)

### Find sheet switches

![CT cuts through random jumps: found, missed and counted as false](results/switches.jpg)

To see where a trace may jump without cutting it, use the [checker](https://github.com/praysimanjuntak/onesheet/releases/download/v0.16.0/onesheet-switches.zip). It writes points to open in VC3D, strongest first:

~~~bash
uv run --frozen switches.py auto_grown_20260420215809610_region_000 review
~~~

[Options and output](docs/unwrapping.md#find-sheet-switches) · [Markers for 237 public meshes](https://github.com/praysimanjuntak/onesheet/releases/download/v0.16.0/onesheet-switches-strict.json)

### How well it finds switches

| | 162 meshes, second look: found, of 156 | False alarms per 100 mm | 139 new meshes, blind: found, of 120 | False alarms per 100 mm |
|---|---:|---:|---:|---:|
| tifxyz-doctor | 20 | 0.49 | | |
| sheetfit | 33 | 0.49 | | |
| sheet-guard | 42 | 0.52 | | |
| OneSheet v0.11 | 50 | 0.38 | 43 | 0.82 |
| **OneSheet v0.16** | **77** | **0.41** | **67** | **1.64** |

**It failed the blind test on false alarms.** With v0.16 frozen, I labelled 6,997 more public traces with SwitchBench's own builder. On the 139 it could judge, v0.16 found 56% of the switches, 20 points more than v0.11. But it raised 1.64 false alarms per 100 mm, and I had allowed 0.6. [Details, and the new answer key for your own detector](docs/unwrapping.md#blind-test-on-new-traces)

Two vision models, reading separately, saw a real jump at 12 and 11 of the 24 places counted as false alarms, and at none of 24 clean ones. No person has checked that, so the scores stay as they are. [Pictures and rules](docs/unwrapping.md#are-the-false-alarms-false)

- **It misses half of the switches**, and two thirds of the gradual ones.
- **Look at every marker before you act on it.** Of 30 random ones, both models saw a jump at 6 and at least one did at 17. I had asked for 12 where both agree, so [this test failed](docs/unwrapping.md#how-many-markers-are-real).
- **Use it on PHercParis4 only.** It [failed on three other scrolls](docs/unwrapping.md#other-scrolls).
- The cutoffs were [fixed in public](https://github.com/praysimanjuntak/onesheet/blob/57721b6be27728b53195dde74082c1cd69c91528/src/winding/step_protocol.json) before v0.15 was scored on these meshes. v0.16 adds [one rule, also fixed first](https://github.com/praysimanjuntak/onesheet/blob/58714874b9bef48124207f51c48f1f6230901aca/src/winding/trust_protocol.json), and is a second look at the same 162 meshes.
- The answer key and scorer are Colin Mark Robinson's [SwitchBench](https://github.com/colinrobinson-labs/scroll-audits). He [rescored v0.11 himself and got the same numbers](https://discord.com/channels/1079907749569237093/1554859912062836807/1584926796506206293).

### Read a finished spiral fit on a laptop

4.4 times faster than the original code on one CPU thread, on six PHerc0332 fits. It can export a surface from a 2.3 GB fit by downloading 318 MB. [Use your own fit](docs/unwrapping.md#sample-a-fitted-spiral-on-cpu)

## Ink

### Train on labels that sit on the right papyrus

Moving labels between two scan resolutions the usual way leaves them about [7 pixels too low and 7 too far right](https://github.com/ScrollPrize/villa/issues/2243). OneSheet puts 46 training masks back in place, 618.8 million labelled pixels, and marks the uncertain edges. [Try six crops of another set first](docs/training.md#try-six-training-crops) · [All training data](docs/training.md)

Billow [fine-tuned his own reader](https://discord.com/channels/1079907749569237093/1582265266975412344/1582738814303084557) on these labels for PHerc0009B. On a segment it had not seen, its score (AUC) rose from 0.721 to 0.735 and 0.729, for two versions of the labels. With shuffled labels it fell to 0.670. That is one run on one segment, and his test labels come from the same teacher. Every fine-tune of Reader V3 of my own on these labels read worse than the original on average.

**Misplaced labels move the ink, also on new scrolls.** I trained Rectina M6 a little further on two scrolls, once with the labels as published and once with all of them moved 7 pixels each way, the size of the error above. On two scrolls it had never seen its ink moves along, by 3.7 to 6.7 pixels each way. Turning and flipping the training crops at random undoes it. [The test](docs/ink.md#do-misplaced-labels-move-the-ink-on-new-scrolls)

![Papyrus of a scroll neither reader had seen, with the outline of the ink that both draw. The outline of the reader trained on moved labels lies further down and right](results/moved-labels.jpg)

**Corrected labels put the ink in its place.** On 28 December Giovanni Pellerano gave away [corrected labels](https://huggingface.co/datasets/evilaliv3/vesuvius-supervised-labels) for 59 training segments, 57 of them about 10 pixels off. I trained two released readers a little further, once with the old labels and once with his. On four scrolls they had never seen, the ink of the first lies 10 pixels off its place, that of the second less than 1 on average, and the corrected labels win all 24 comparisons in average precision (0.737 against 0.712). Moved back to its place, the ink of the first is found equally well. Such a short training only shows which labels are better: both kinds read worse than the released readers (0.778). [The test](docs/ink.md#do-the-corrected-labels-make-better-readers)

### Pick the right ink reader

![Blank papyrus called ink by four readers on four scrolls: Reader V5 averages 14.8%, Argus V3 17.2%, Rectina M6 17.3%, Reader V3 20.0%](results/readers.png)

Reader V5 came out on 22 December. It has the best average of the five readers here that never trained on any of the four scrolls: at the same share of ink found, it calls the least blank papyrus ink. It beats Reader V3 on all four, Rectina M6 on three, Argus V3 and KALAMOS S on two. [Test and limits](docs/ink.md#reader-v5)

**Someone else gets the same numbers.** AndreasHad ran this test on his new reader [KALAMOS](https://github.com/AndreasHad04/kalamos), with the script as it is, and repeated Argus V3 and Reader V5 with the same result. He reports 12.2% for his large model, whose parent had learned from one of the four scrolls, and 15.8% for his small one, which had not. I get 12.2% and 15.9%. Even without that scroll the large one is the best reader here, but it needs 6 to 14 minutes for a window, and it [may not be used for the 3D ink prize](docs/ink.md#reader-v5).

**It already answered a question.** Does training on blank backs make a reader mark less false ink? arsenic used two scrolls of this benchmark as fresh test scrolls in his study [QuietInk](https://github.com/Ammar-S-Malik/QuietInk), with 21 trained models. The answer is no.

**People measure their own readers with it.** Lucas ran all eight windows with his MIT-licensed readers [TriGeoInk3D](https://github.com/laoniandisko/trigeo-ink-3d#d-third-party-community-benchmark-onesheet-bench-full-15679236-sha-256-verified-pixels-zero-tuning). On the three scrolls they had never seen he reports 19.8% on average for his best set, against 17.8% for Reader V5 and 21.3% for Rectina M6. And pifulicaa checked [InkTab](https://github.com/pifulicaa/inktab), which finds ink in a browser tab, against these numbers: on five windows its Reader V5 differs by at most 0.02 points.

Test your own reader the same way: [score its maps](docs/ink.md#bench-full) on 15,679,236 labelled positions. Or see, without running a model, how much blank papyrus Rectina M4 to M6 call ink [at another recall](docs/ink.md#rectina-score-tables).

- **Set the threshold on the surface you read.** For Reader V5, one set on three scrolls for 4% false alarms gave 0.1% to 27% on the fourth. The older readers I tested missed too.
- **The faster file format depends on your CPU.** For one M6 tile, FP32 was faster on an Intel i7 (478 against 1,073 ms), INT8 on an Apple M2 (729 against 945 ms). Jamie [saw the same on an Intel server](https://discord.com/channels/1079907749569237093/1583629269102497884/1585394359346659553), where INT8 took about three times as long as FP32. [Timings](docs/ink.md#rebuild-the-cpu-comparison)
- Archie Fox [built the small version of this benchmark, eight crops, into vesuvius-lite](https://github.com/archie-fox/vesuvius-lite/blob/v0.9.0/README.md). Since v0.9.0 it picks the format by CPU, because of these timings.

## Credits

Scans, traces, Lasagna fields and reviewed windings: Vesuvius Challenge and contributors. Each guide names the people whose labels, readers and tools it uses. Code is MIT. Derived data and weights are CC BY-NC 4.0. See [LICENSE](LICENSE).
