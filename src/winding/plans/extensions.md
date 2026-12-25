# Does the count catch the slow climbs that the cutter misses?

Written 25 December 2026, 20:45 WIB, before any count of these slices was held against these extensions.

**Why.** AnonymousCat (waleed2247, [papyrus-ridge-tracer](https://github.com/waleed2247/papyrus-ridge-tracer/blob/fa1d1a954d4096ed21ee94a3ba4235d3449054cd/continuation/ONESHEET.md)) ran OneSheet v0.19's cutter over his 28 extensions of PHerc0139 surfaces. By Mihajlo Nestorovic's benchmark 20 of them fail (over 10% wrong or uncovered). The cutter flagged or refused 18 of the 20 and 3 of the 8 good ones. Both misses, on w059, drift away slowly without a step, and the cutter kept 100% of them. v0.20 has a second check, link_windings.py, which holds a patch against lattice-unroll's winding count. Nobody has tried it on somebody else's traces.

**Input.** His 28 predictions, rebuilt with his own code at the commit above and checked against his published scores. Every fourth row and column, as in his test of the cutter. The team's surface tracks of the slices they lie in, counted by link_windings.py of v0.20 at its defaults, in windows of at most 1,500 slices.

**The check.** An extension is flagged when link_windings.py leaves it out: fewer than 95% of its vertices with a numbered track within 4 voxels agree on one winding, or fewer than 30 have one. No setting is changed.

**Claims.**
1. "It catches what the cutter missed": both w059 misses are flagged.
2. "Together they miss nothing": every one of the 20 failures is flagged by the cutter or by the count.
3. "It is no worse alone": the count flags at least 18 of the 20 failures and at most 3 of the 8 good ones.

All 28 rows are published whatever comes out. 28 cases on four windings are few, and long extensions fail more often, so length alone sorts them well too (his remark). That goes on the page.
