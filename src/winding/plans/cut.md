# Cut a patch where the winding changes, instead of leaving it out

Written 28 December 2026, 04:09 WIB, before any fit with cut strips was started.

**Why.** link_windings.py leaves out a patch if fewer than 95% of its vertices agree on one winding. With the team's fibre strips that failed: 62%, 43% and 55% of them went, and the fit got worse (first window 50.3 against 54.2 without the count, second 56.9 against 58.4). A strip that is left out has 77% of its vertices on one winding in the median. samvsn cuts such patches and measured 5.0 points for it with his own (3.0 to 7.4, two windows).

**What is new.** link_windings.py --cut (release_next/link_windings_v022.py): such a patch is cut where the winding changes, 40 voxels around the change are left out, and every piece that lies on one winding stays. Without the option the tool gives the same table as v0.21.0 (checked on the strips of the first window). In the first window it keeps 68% of the vertices of the strips instead of 30%.

**Fits, arm FC.** The strips round the scroll, cut and linked with our own count (lattice-unroll), settings of the two commands, 30,000 steps, seed 1, three windows. Same input as FH and FL otherwise.

**Claims.**
1. FC is ahead of FL (left out instead of cut) in each window.
2. FC is ahead of FH (the strips without any count) in the mean, and the pooled 95% interval lies above zero.

If claim 1 holds, --cut goes into the tool as an option and the page recommends it for long traces and strips. If claim 2 fails, the page says that the count does not help strips even then. The two commands themselves do not change: of their patches 97% of the area passes anyway.
