# OneSheet

**OneSheet cuts traced surfaces where they jump to another sheet, and puts ink labels back on the papyrus they describe.** It also shows which ink reader to trust on your scroll. Everything uses public data and runs on a laptop. Tests that failed are listed next to the ones that passed.

[Unwrapping](#unwrapping) · [Ink](#ink) · [All releases](docs/releases.md) · [Run from source](docs/reproduce.md)

## Unwrapping

A trace that slips onto the next sheet still looks smooth. A spiral fit built on it, or ink read from it, then mixes two layers of text.

### Cut a trace where it changes sheet

![One traced surface before and after the cut, with CT sections showing it step to the next sheet](results/cut.jpg)

Get the [kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.12.0/onesheet-pieces.zip) and run it with [uv](https://docs.astral.sh/uv/):

~~~bash
uv run --frozen split_mesh.py apply auto_grown_20260421165403705_region_002 pieces
~~~

You get this mesh back as separate tifxyz pieces. No vertex moves. The kit covers 1,033 PHercParis4 meshes, and works on your own PHercParis4 trace too. [How to use the pieces in a fit](docs/unwrapping.md#export-fitting-patches)

On 796 other meshes it broke 3,290 of 11,840 links between different sheets and kept 93% of the area. A plain cutoff broke 1,984. **Most bad links remain, and no spiral fit has been improved with it yet.** Look at each piece before you fit it. [Evidence](docs/unwrapping.md#whole-patch-comparison)

### Find sheet switches

![CT cuts through random jumps: found, missed and counted as false](results/switches.jpg)

To see where a trace may jump without cutting it, use the [checker](https://github.com/praysimanjuntak/onesheet/releases/download/v0.16.0/onesheet-switches.zip). It writes points to open in VC3D, strongest first:

~~~bash
uv run --frozen switches.py auto_grown_20260420215809610_region_000 review
~~~

[Options and output](docs/unwrapping.md#find-sheet-switches) · [Markers for 237 public meshes](https://github.com/praysimanjuntak/onesheet/releases/download/v0.16.0/onesheet-switches-strict.json)

### How well it finds switches

| 162 public meshes it was not tuned on | Switches found, of 156 | False alarms per 100 mm |
|---|---:|---:|
| tifxyz-doctor | 20 | 0.49 |
| sheetfit | 33 | 0.49 |
| sheet-guard | 42 | 0.52 |
| OneSheet v0.11 | 50 | 0.38 |
| **OneSheet v0.16** | **77** | **0.41** |

Two vision models, reading separately, saw a real jump at 12 and 11 of the 24 places counted as false alarms, and at none of 24 clean ones. No person has checked that, so the scores stay as they are. [Pictures and rules](docs/unwrapping.md#are-the-false-alarms-false)

- **It misses half of the switches**, and two thirds of the gradual ones.
- **Look at every marker before you act on it.** Of 30 random ones, both models saw a jump at 6 and at least one did at 17. I had asked for 12 where both agree, so [this test failed](docs/unwrapping.md#how-many-markers-are-real).
- **Use it on PHercParis4 only.** It [failed on three other scrolls](docs/unwrapping.md#other-scrolls).
- The cutoffs were [fixed in public](https://github.com/praysimanjuntak/onesheet/blob/57721b6be27728b53195dde74082c1cd69c91528/src/winding/step_protocol.json) before v0.15 was scored on these meshes. v0.16 adds [one rule, also fixed first](https://github.com/praysimanjuntak/onesheet/blob/58714874b9bef48124207f51c48f1f6230901aca/src/winding/trust_protocol.json), and is a second look at the same meshes.
- The answer key and scorer are Colin Mark Robinson's [SwitchBench](https://github.com/colinrobinson-labs/scroll-audits). He [rescored v0.11 himself and got the same numbers](https://discord.com/channels/1079907749569237093/1554859912062836807/1584926796506206293).

### Read a finished spiral fit on a laptop

4.4 times faster than the original code on one CPU thread, on six PHerc0332 fits. It can export a surface from a 2.3 GB fit by downloading 318 MB. [Use your own fit](docs/unwrapping.md#sample-a-fitted-spiral-on-cpu)

## Ink

### Train on labels that sit on the right papyrus

Moving labels between two scan resolutions the usual way leaves them about [7 pixels off the papyrus they describe](https://github.com/ScrollPrize/villa/issues/2243). OneSheet puts 46 training masks back in place, 618.8 million labelled pixels, and marks the uncertain edges. [Start with six crops](docs/training.md#try-six-training-crops) · [All training data](docs/training.md)

Billow [fine-tuned his own reader](https://discord.com/channels/1079907749569237093/1582265266975412344/1582738814303084557) on these labels for PHerc0009B. On a segment it had not seen, its score (AUC) rose from 0.721 to 0.735. With the same labels shuffled it fell to 0.670. That is one run on one segment, and his test labels come from the same teacher. Our own fine-tunes of Reader V3 have not reliably beaten the original.

### Compare readers on the same papyrus

![How often each reader marks labelled non-ink as ink, on four scrolls](results/rectina.png)

~~~bash
uv run --no-project --with numpy python rectina_counts.py --recall .90
~~~

Run that in the [Rectina kit](https://github.com/praysimanjuntak/onesheet/releases/download/v0.14.0/onesheet-rectina.zip) to compare M4, M5, M6 and Reader V3 at any threshold. To test your own reader, [score its maps](docs/ink.md#bench-full) on 15,679,236 labelled positions across four scrolls.

- **Check the threshold on the surface you are reading.** One set on three scrolls for 4% false alarms gave 0.56% to 22% on the fourth. [Table](docs/ink.md#rectina-score-tables)
- **The faster file format depends on your CPU.** For one M6 tile, FP32 was faster on an Intel i7 (424 against 1,073 ms), INT8 on an Apple M2 (729 against 954 ms). [Timings](docs/ink.md#rebuild-the-cpu-comparison)
- Archie Fox [built this benchmark into vesuvius-lite](https://github.com/archie-fox/vesuvius-lite/blob/v0.6.0/vesuvius_lite/bench.py#L47-L58) and used it to test his fix for an INT8 problem it had shown.

## Credits

Scans, traces, Lasagna fields and reviewed windings: Vesuvius Challenge and contributors. Each guide names the people whose labels, readers and tools it uses. Code is MIT. Derived data and weights are CC BY-NC 4.0. See [LICENSE](LICENSE).
