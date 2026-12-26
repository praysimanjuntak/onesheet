# The count from tracks alone against the team's best fit, on lines neither ever used

Written 26 December 2026, 11:56 WIB, before the test.

**Question.** On PHerc0332 our count and the team's spiral fit FR20 disagree about every fifth step from one sheet to the next, and our page says that we cannot tell which is right. The count needs no human work: surface tracks go in, Matt Watts' lattice-unroll numbers them, link_windings.py runs it. FR20 learned from 303 hand-traced fibres, anchors, strips and 50,789 patches, and from the same tracks. Which of the two follows the papyrus better?

**Judges.** From the team's own evaluation set (dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505). Neither FR20 nor the count ever used them.
- The 51 hand-traced slice lines, z 2738 to 4132. Each follows one sheet for about three turns, near windings 49 to 53.
- The 22 held-back hand-traced fibres (3,522 points).
- The 597 held-back graph patches, with the share of their area that the fits satisfy.

**Seen before this plan.** FR20's published totals (88.03 and 88.00% of the line points within half a winding, 74.94 and 75.35% of the held-back patch area). The count between z 6000 and 7000, from the older tracks. While reading the layout of the score file, the values of two held-back patches. Nothing of the count below z 6000, nothing of it on the lines or on these fibres, and no link between our check and the score of a patch.

**Fixed.** Script count_lines.py, SHA-256 cd7f60f201b224583027ac91d062cb0bbe8c88bbda2ead6f3cbe9a7d9ede08ce. Tracks: the team's PHerc0332_20251211183505_surface_m7_tta_L2_th0.3. Windows of 2,000 slices from z 690, 1690, 2690, 3690, 4690, 5690 and 6398; a point belongs to the window with the nearest middle, a patch to the window that holds most of it. A point of a line counts if a numbered track lies within 4 voxels. It is right if it is less than half a winding from the median of its line, which is the team's own rule. FR20 is scored on exactly the same points, as the mean of its two seeds. Intervals: 4,000 draws of blocks of five neighbouring lines, of whole fibres, of whole patches. Our check of a patch is the published one: at least 30 vertices with a track nearby and 95% of them on one winding.

**Claims.**
1. On the 51 lines the count is right at 85% or more of its points.
2. On the held-back fibres that go round it is right at 85% or more, as the mean of the fibres.
3. FR20 satisfies a larger share of the held-back patches that pass our check than of those it flags, and the 95% interval of the difference lies above 0. The same for the fit before it, WC21.

**Not claimed, but reported either way.** Whether the count or FR20 is right at more of these points.

Everything gets published, whichever way it comes out.
