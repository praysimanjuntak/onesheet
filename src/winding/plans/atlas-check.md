# Does the check find bad patches on four scrolls nobody tuned it on?

Written 25 December 2026, before any patch of these four scrolls was judged.

**The check.** onesheet's link_windings.py at its defaults: a grown patch is kept when at least 95% of its vertices with a numbered track within 4 voxels agree on one winding of lattice-unroll. It was chosen on PHerc0139, by AndreasHad's unrolling, and has since been seen on PHerc0332 (FR20) and in PHercParis4 (a fit with only checked patches).

**The judge.** ATLAS-15k (Qual, MIT), 14,678 traced patches of the writing side in 28 scrolls. It never touches the check. `atlas_judge.py`, SHA-256 at the end, was calibrated on PHerc0139 only: a vertex that lies straight above or below an ATLAS patch is on its sheet up to 45 um away and off it from 75 um; between the two the distances have a gap. A grown patch counts with at least 5 vertices on the sheet and 10 in all. Pairs of one vertex on and one off are wrong pairs. Intervals draw whole ATLAS patches again.

**Seen on PHerc0139 (z 4500-6000, 10,000 grown patches, 190 ATLAS patches):** all 2.3% (1.8 to 3.0), kept 1.6% (1.2 to 2.0), left out 12.5% (8.9 to 16.3). The numbers are lower than AndreasHad's (4.6, 2.3, 24.4), because an ATLAS patch only sees 4 mm at a time.

**The test.** All free scrolls whose ready-made tracks and ATLAS patches lie in the same scan, with at least 50 ATLAS patches in the slices. Slices and patches are those of the ready-made sets, fixed this morning (sets2.sh, 5,000 patches each, axis found by lattice-unroll itself):

| Scroll | Scan | Slices | ATLAS patches |
|---|---|---|---:|
| PHerc0814 | 20250804134230 | 10500-11500 | 83 |
| PHerc0841 | 20250821151531 | 10500-11500 | 109 |
| PHerc0306B | 20250521133212 | 9700-10700 | 225 |
| PHerc0846A | 20250728152254 | 8800-9800 | 84 |

PHerc0343 has 18 there. It is reported too, but does not count.

**Claims.**
1. "The check finds bad patches on scrolls it has never seen": in every one of the four, the patches left out have at least three times the share of wrong pairs of the kept ones.
2. "What it keeps is cleaner": with every scroll counting the same, the kept patches have fewer wrong pairs than all patches, and the 95% interval of that difference lies above zero.
If one scroll fails the first, the page says which.

atlas_judge.py: 715c07071aef4bc1ef637b12384fbf42274d40ca261091cf4d54512167d77ac4
