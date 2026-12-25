# The automatic set with counted windings: better than checked patches?

Written 25 December 2026, 07:44 WIB, before any fit with this input.

**Why.** The automatic set (large grown patches plus unchecked traces with health 0.8 or more) is ahead of the checked patches in two windows and behind in the third (z 8000-9000, 70.0 against 74.8, seed 1). All these fits miscount windings. Matt Watts' lattice-unroll (4394516, MIT) gives every published surface track one exact whole winding number, on the processor alone. The grown patches are made of the same tracks, so every patch can take its number.

**Seen so far, z 9900-10900 only.** By spiralfiteval lattice-unroll's own surfaces have 5.6% slips per winding and 84.9% of the human pairs exact, the fits 13.9 to 14.4% and 75 to 77%. Of 14,818 patches 14,399 get a clear number, and in the median patch 99.8% of the vertices agree. Nothing known for the other two windows, no fit run.

**Input.** lattice_rel.py as of now: a patch takes the number most of its vertices find on the nearest track point within 4 voxels, if at least 30 do and 80% agree. 30,000 random outward rays per window; up to 12 patches a ray meets become one relative-winding collection. No human annotation, and no setting is changed after a fit.

**Arm** `sparse_GHL`: the automatic set, plus these collections in the fitter's 'drawn' slot, `sample_count_relative_winding_pcls` 500 (Villa's 48 would draw 5 per step in 1,000 slices) and no strip snap. Everything else as in the other arms (Villa 5a4388f, 30,000 steps).

**Fits.** Seeds 1 to 3 in all three windows, as far as time allows before 28 December, at least seed 1 everywhere. The page says how many.

**Claims.**
1. "Counted windings help": pooled 95% interval of GHL minus GH above zero.
2. "Better than checked patches": pooled 95% interval of GHL minus 'checked patches' above zero, and ahead on the mean of the seeds in all three windows.
Pooled as in automatic_mix_plan.md: mean of arcs, fibres and winding annotations, whole annotations drawn again.

**Named on the page whatever comes out:** lattice-unroll is Matt Watts' work, its settings are those of his README, and its own surfaces are scored beside the fits.
