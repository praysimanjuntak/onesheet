# Our patches with somebody else's winding numbers

Written 28 December 2026, 02:35 WIB, before any fit with these numbers was started.

**Why.** samvsn found (his page of 27 December, 19:20 UTC) that his patches gain 5.2 points when they are numbered by the windings that sheetwalk publishes instead of by his own count. `link_windings.py` can count only by itself. If the same helps our patches, everybody who has finished windings can skip the count, the slowest step of our second command.

**Seen before.** The two counts against people's marks in z 9900 to 10900: winding marks 85.0% right for lattice-unroll (579 pairs), 88.0% for sheetwalk (760 pairs, it covers more), arcs 95.0% and 93.3%. The scores of the strips FH in three windows, of FA in one. No fit with these numbers.

**What is new.** `link_windings.py --windings FOLDER --axis AXIS --z LOW HIGH` (release_next/link_windings_v022.py): the numbers come from finished windings, one tifxyz folder a turn. Everything after that is as before: a patch is kept if 95% of its vertices agree, the rays are the same.

**Input.** The kept patches of the two commands (arm GL, by lattice-unroll's count), all three windows. A patch that disagrees by sheetwalk's windings is left out as well. So this arm, S, has at most the patches of GL, and only the numbers are new. sheetwalk: release scrolls-1.1.0, PHercParis4 (CC BY-NC 4.0).

**Fits.** As every other row: Villa 5a4388f, 30,000 steps, seed 1, the settings of GL.

**Claims.**
1. S is ahead of the two commands in the mean over the three windows, and the 95% interval lies above zero.
2. S is ahead in each window.

**What follows.** If both hold, the page recommends finished windings where they exist. If only the first holds, it says so. If neither, the option is still published with the numbers, as a way to save the count, and the page says that it brings no better fit.

**Caution, said on the page.** sheetwalk's weights were chosen on slices 8,448 to 11,520 of this scroll, by people's rows of points. That takes in the first window and half of the third, not z 13400 to 14400. So the second window is the only clean one, and it is shown by itself.

**Machine.** The rented RTX 5080 of the strip fits. One seed.

---

**Changed at 02:34 WIB, before any fit with these numbers was started.** The link step alone was run for the first window: 9,822 of the 13,090 patches agree by sheetwalk's windings, 25% do not. All of them had passed our own count, so there it is more likely his winding that steps, and leaving them out would tear holes that have nothing to do with the numbers. So: **S gets exactly the patches of the two commands, all of them, and only the winding steps are exchanged.** The steps come from the patches that agree by his windings (95% of the vertices, as before). Claims, judge and caution stay. Also seen by now: the counts against people's marks in the second window, winding marks 99.6% (571 pairs) for lattice-unroll and 99.7% (870) for sheetwalk, arcs 97.4% and 99.5%.
