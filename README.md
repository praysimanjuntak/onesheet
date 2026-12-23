# OneSheet

**OneSheet helps you unwrap on the right sheet and train on the right papyrus.** A cutter for traces that jump to another sheet, ink labels put back where they belong, and a setting that can make or break a spiral fit. It also shows which ink reader to trust on your scroll. Everything uses public data, and the tools run on a laptop. Tests that failed are listed next to the ones that passed.

[Unwrapping](#unwrapping) · [Ink](#ink) · [All releases](docs/releases.md) · [Run from source](docs/reproduce.md)

## Unwrapping

### Keep the surface tracks in a spiral fit

**Test this on your region before you use it.** It helped a lot in one window of PHercParis4. In a second window, the first fit came out the other way round: 73.8% without tracks, 63.8% with every track kept. I am finding out why.

![One slice of PHercParis4 in three fits. Without tracks 50 of 239 human points are on the wrong winding. With Villa's 16-voxel rule the fit is torn. With every track kept none is wrong](results/tracks.jpg)

Surface tracks are thin lines drawn automatically along the predicted sheets. By default Villa's spiral fitter throws away all of them within 16 voxels of a patch. The sheets of PHercParis4 lie closer together than that, so each patch also silences its neighbours. This switches the tracks on and keeps them all:

~~~json
{"input_use_tracks": true, "track_exclusion_radius": 0}
~~~

| First window, z 9900–10900: points on the right sheet | Human arcs | Human fibres | Winding notes |
|---|---:|---:|---:|
| No tracks, Villa's default | 73.0% | 29.0% | 64.5% |
| Tracks with the 16-voxel rule | 64.1% | 34.3% | 63.9% |
| **Every track kept** | **83.3%** | **41.2%** | **71.5%** |

Nine fits of PHercParis4 with the same checked patches, three seeds each. No fit saw these human annotations. Keeping the tracks wins in every seed there. With the rule on, tracks look useless, which is what Villa [found in August](https://github.com/ScrollPrize/villa/pull/1651) before switching them off for everyone.

It has a price: the surface gets rougher, and two windings share a sheet more often. [Evidence, costs and limits](docs/unwrapping.md#keep-the-surface-tracks-in-a-spiral-fit)

### Cut a trace into pieces that stay on one sheet

A trace that slips onto the next sheet still looks smooth. A spiral fit built on it, or ink read from it, then mixes two layers of text.

![One traced surface before and after the cut, with CT sections showing it step to the next sheet](results/cut.jpg)

Get the [kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.17.0/onesheet-clean.zip) and run it with [uv](https://docs.astral.sh/uv/) on your own trace or a public one:

~~~bash
uv run --frozen clean_mesh.py auto_grown_20260421165403705_region_002 pieces
~~~

You get tifxyz pieces the spiral fitter can read. No vertex moves. It works on PHercParis4 and PHerc0139, without a GPU. [Options](docs/unwrapping.md#cut-traces-for-a-spiral-fit)

PHercParis4 has 40,782 auto-grown traces nobody has checked. Villa's fitter picks points inside a trace and pulls them onto one sheet. In 8 of 100 such pairs the two points lie on different sheets. After this cut it is 1 in 100:

| 796 other traces | Pairs on different sheets | Area kept | Typical piece, quads a side |
|---|---:|---:|---:|
| As published | 8.1% | 100% | 553 |
| Cut every 32 rows and columns | 3.9% | 95% | 30 |
| OneSheet v0.12 | 5.2% | 93% | 482 |
| **OneSheet v0.17** | **1.2%** | **66%** | 114 |

It was not tuned on these traces, but it is the third recipe I tried on them. It drops a third of the area and misses jumps that climb slowly. [Evidence, limits and other scrolls](docs/unwrapping.md#how-clean-are-the-pieces)

**It helps a default spiral fit a little.** Without any trace, Villa's default fit of PHercParis4 z 9900–10900 keeps 25% of the human annotations it never saw on the right winding. With the 4,537 unchecked traces that cross that window it keeps 48%, and 49% when they are cut first. That is ahead in each of three seeds with half the area: better on human arcs and winding annotations, worse on fibres. Cutting them into plain tiles makes the fit worse (44%). In a fit with every surface track kept, cut traces took the score from 62% to 63%, uncut ones to 61%. That is the first of three seeds. [Every score](docs/unwrapping.md#does-a-fit-get-better)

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

Moving labels between two scan resolutions the usual way leaves them about [7 pixels off the papyrus they describe](https://github.com/ScrollPrize/villa/issues/2243). OneSheet puts 46 training masks back in place, 618.8 million labelled pixels, and marks the uncertain edges. [Start with six crops](docs/training.md#try-six-training-crops) · [All training data](docs/training.md)

Billow [fine-tuned his own reader](https://discord.com/channels/1079907749569237093/1582265266975412344/1582738814303084557) on these labels for PHerc0009B. On a segment it had not seen, its score (AUC) rose from 0.721 to 0.735. With the same labels shuffled it fell to 0.670. That is one run on one segment, and his test labels come from the same teacher. Our own fine-tunes of Reader V3 have not reliably beaten the original.

### Compare readers on the same papyrus

![Blank papyrus called ink by four readers on four scrolls: Reader V5 averages 14.8%, Argus V3 17.2%, Rectina M6 17.3%, Reader V3 20.0%](results/readers.png)

Reader V5 came out on 22 December. A day later it has the best average here, on four scrolls it never trained on. It beats Reader V3 on all four, Rectina M6 on three and Argus V3 on two. [Test and limits](docs/ink.md#reader-v5)

Test your own reader the same way: [score its maps](docs/ink.md#bench-full) on 15,679,236 labelled positions. Or [pick another threshold](docs/ink.md#rectina-score-tables) for these readers without running a model.

- **Set the threshold on the surface you read.** One set on three scrolls for 4% false alarms gave 0.1% to 27% on the fourth.
- **The faster file format depends on your CPU.** For one M6 tile, FP32 was faster on an Intel i7 (424 against 1,073 ms), INT8 on an Apple M2 (729 against 954 ms). [Timings](docs/ink.md#rebuild-the-cpu-comparison)
- Archie Fox [built this benchmark into vesuvius-lite](https://github.com/archie-fox/vesuvius-lite/blob/v0.9.0/README.md). Since v0.9.0 it picks the format by CPU, because of these timings.

## Credits

Scans, traces, Lasagna fields and reviewed windings: Vesuvius Challenge and contributors. Each guide names the people whose labels, readers and tools it uses. Code is MIT. Derived data and weights are CC BY-NC 4.0. See [LICENSE](LICENSE).
