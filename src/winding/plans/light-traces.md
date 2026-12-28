# Unchecked traces with less weight, on top of every checked patch

Written 24 December 2026, 14:20 WIB. Known at this point, seed 1 only: z 9900-10900 checked 55.6, plus uncut traces 63.0, plus cut pieces 60.6; z 13400-14400 checked 73.8, plus uncut traces 71.9 (cut pieces still running). No fit with less weight has run.

**Idea.** Where checked patches leave a gap, extra traces repair the count. Where the fit is already right, they disturb it a little. Drawn less often than checked patches, they should still fill the gaps, where nothing competes with them.

**Arms.** All checked patches plus the unchecked traces of the window, uncut or cut by OneSheet, each drawn 0.3 times as often as its area gives. 0.3 is the example in Villa's own description of `patch_sampling_name_weights`; no other factor will be tried on these windows. Everything else as in 'checked, no tracks'.

**Order.** Seed 1 in the first two windows. Of the four ways to add the traces (uncut or cut, full or 0.3 weight) the one whose smaller gain over 'checked, no tracks' in the two windows is largest goes on to seeds 2 and 3 there and to seeds 1 to 3 in z 8000-9000.

**Main number.** Mean of human arcs, human fibres and human winding annotations. Shown beside it: each of the three, and intervals from drawing whole annotations again.

**Recommended** if it beats 'checked, no tracks' by the usual rule in the first two windows (ahead in every seed, mean gain above the largest spread between seeds) and is ahead on the mean of three seeds in the third. If it holds in fewer windows, the pages say which.

**Arcs** were partly drawn on these traces (44% of their points in the first window lie within half a voxel of one). So fibres and winding annotations are named first.
