# Grown patches with counted windings: the recipe that works on any scroll

Written 25 December 2026, 09:05 WIB, before any fit with this input.

**Why.** The sealed arm GHL (counted_windings_plan.md) contains the healthy traces, and those exist only for PHercParis4. On any other scroll the recipe is: grow patches, count windings with Matt Watts' lattice-unroll, link the two. This arm tests exactly that.

**Seen so far.** GHL's first fit (z 9900-10900) is running, no score yet. lattice-unroll's own surfaces have 84.9%, 98.7% and 96.0% of the human pairs exact in the three windows, my fits 75 to 77%, 63 to 98.6%, and 75 to 77%. On PHerc0139, against AndreasHad's unrolling, the grown patches have 7.1% wrong pairs, those of which 95% of the vertices agree on one winding 4.2%, and the rest 24%.

**Input.** The large grown sets as they are (13,601, 25,869 and 20,707 patches), run through onesheet's link_windings.py with its defaults: only patches of which at least 95% of the vertices with a numbered track within 4 voxels agree on one winding, and 30,000 random outward rays. No human annotation, and no setting is changed after a fit.

**Arm** `sparse_GL`: those patches as `verified_patches` and the rays in the fitter's 'drawn' slot, with the same two settings as GHL (`sample_count_relative_winding_pcls` 500, no strip snap). Everything else as in the other arms (Villa 5a4388f, 30,000 steps).

**Fits.** Seed 1 in all three windows first, seeds 2 and 3 as far as time allows before 28 December. The page says how many.

**Claims.**
1. "Counting windings helps grown patches": pooled 95% interval of GL minus the same grown patches alone (Glarge) above zero.
2. "Better than checked patches": pooled 95% interval of GL minus 'checked patches' above zero, and ahead on the mean of the seeds in all three windows. If only the interval is above zero, the page says "better on average" and names the window that is behind. If the interval contains zero, it says "as good as" only when its lower end is above -3.
Pooled as in automatic_mix_plan.md: mean of arcs, fibres and winding annotations, whole annotations drawn again.

**Second scroll.** PHerc0139, z 4500 to 6000, against the published windings, as in run139: the same recipe from the tool's own 10,000 patches, beside the same patches without counted windings. Reported whatever comes out.

**Named on the page whatever comes out:** lattice-unroll is Matt Watts' work, its own surfaces are scored beside the fits, and Rotem Ash's wraplink came first with winding hints made from OneSheet's pieces.
