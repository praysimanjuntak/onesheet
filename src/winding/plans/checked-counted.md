# Does counting the windings also help a fit that has checked patches?

Written 25 December 2026, 17:12 WIB, before any fit with this input.

**Why.** Grown patches with counted windings beat checked patches without them in all three regions (one fit each so far: 65.6, 80.4 and 78.0 against 55.5, 73.8 and 74.8). Whoever has checked patches will ask what the count does for those.

**Input.** Every checked patch, as in 'checked patches', none left out. Beside them the winding steps that link_windings.py of v0.20 writes for these patches at its defaults. The steps join only patches of which at least 95% of the vertices agree on one winding.

**Seen so far.** In z 9900-10900 that is 8,102 of 9,424 checked patches. In grown patches of the same region it is 97% of the area. No fit has run.

**Arm** `sparse_VL`: the settings of 'checked patches' plus the steps and the two settings of `sparse_GL` (`sample_count_relative_winding_pcls` 500, no strip snap). Villa 5a4388f, 30,000 steps.

**Fits.** Seed 1 in all three regions. More seeds only if time allows before 28 December, and the page says how many.

**Claims.**
1. "The count helps checked patches too": the pooled 95% interval of VL minus 'checked patches' lies above zero, and VL is ahead in all three regions.
2. "Checked patches with the count beat grown patches with the count": the same for VL minus GL. If the interval contains zero, the page says that people's patches no longer make a measurable difference, with the interval.

Pooled as in automatic_mix_plan.md: mean of arcs, fibres and winding annotations, whole annotations drawn again.
