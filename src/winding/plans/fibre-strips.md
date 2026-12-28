# Do the team's automatic fibre strips give a spiral fit as much as the two commands?

Written 27 December 2026, 23:55 WIB, finished and sealed 28 December, before the first of these fits. Seen before: the format of a few strips, that Villa's loader takes them (682 of 682), and how many touch each window in a sample. No score.

**Why.** The prize page asks inputs for the spiral fit to be compared "against our existing ones: our fiber traces and winding inference model". The winding inference is in every fit already. The fibre traces are missing.

**Input of the team.** The strips of Bruniss's fibre strip model on PHercParis4, as he published them: spiral_datasets/PHercParis4/fiber_strips/101526/fibers_deduped.zip (8,996,175,451 bytes), overlaps removed, 31,389 horizontal and 29,519 vertical ones. His own advice: mask points with an expected error of 2.0 and more (Discord, 15 October, 1560273058395332709). Used exactly so, as patches, every strip that touches the window.

**Fits.** Villa 5a4388f, 30,000 steps, seed 1, settings of the grown patches (sparse_G), nothing else added.
- FH: horizontal strips. FA: all strips. Vertical fibres lie on the back of the sheet, a few voxels off, so FA may lose by that. Both run in the first window (z 9900 to 10900). **The one with the higher mean of the three kinds goes on to the other two windows,** so the team's input gets the better of two settings and mine does not. The other one may run there as well if time is left, then both are shown.
- FL, if time allows: the same strips after link_windings.py at its defaults (checked, linked). Does the count help the team's own strips?

**Judge.** Unchanged: human arcs, hand-traced fibres and winding marks that no fit saw, mean of the three, within 0.45 winding and 6 voxels. Caution: the hand-traced fibres follow the same kind of thing as the strips, so this kind may favour them. All three kinds are shown one by one.

**Claims.**
1. The two commands (65.7, 79.7, 78.0) are ahead of the strips in all three windows.
2. The pooled 95% interval of the difference lies above zero.
3. FL is ahead of the strips without the count, in the first window.

If a claim fails, the page says so in the same place, and if the strips win, the entry names them as the better input.

**Machine.** These fits run on a rented RTX 5090, two at a time, the ones they are held against ran on an RTX 4070 SUPER. Same code, same steps, same seed.

**Limits, fixed now.** One seed. The strips were made for tracing and for a fit with many other inputs, nobody says that they are meant to stand alone. PHercParis4 is the scroll their models were trained on.

---

**Addition, 28 December, 01:21 WIB, before any score was seen.** The rented machine (now an RTX 5080 with a fixed price; the 5090 was taken away while the first two fits were loading) turned out four to five times as fast as expected. So more can run:
- FH and FA run in all three windows. The rule stays: the claims are judged on the kind that is better in the first window.
- FL, "the strips with our check and count": link_windings.py of v0.21.0 at its defaults on the strips of that better kind, fitted with the settings of the two commands (sparse_GL), in all three windows. Claim 3 is judged on all three then: FL ahead of the same strips without the count in each window.
- B, "both together": the strips of that better kind and the kept patches of the two commands (the ones of sparse_GL), one count over all of them, the same settings. No claim, one question: is B ahead of the two commands? The page says "helps" only if B is ahead in all three windows and the pooled 95% interval lies above zero. Otherwise it says that it brings nothing measurable.
- Second fits (seed 2) of the checked patches and of the two commands in z 8000 to 9000, where the page has one fit each. They go into the averages, whatever they are.
Everything that finishes is published.
