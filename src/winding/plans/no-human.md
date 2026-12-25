# Can machine-grown patches replace checked ones in a spiral fit?

Written 24 December 2026, 18:32 WIB. The large sets for z 13400-14400 and z 8000-9000 are still growing, and no fit with one has run there.

**Seen so far, z 9900-10900, seed 1.** Mean of human arcs, fibres and winding annotations: nothing added 28.5, 7,787 graph patches of every size 43.7, unchecked auto-grown traces 46.7, checked patches 55.5 (mean of three seeds). The small set lacked coverage, so I grew more: 13,601 patches from 0.1 cm2 (3,355 cm2) reach 56.6. That is after the fact. It needs fresh windows and seeds.

**Input.** Villa's grow_track_graph.py (5a4388f) on the published surface tracks, as shipped. Per window 40,000 seeds drawn at random (seed 2) from the longest tenth of the tracks wholly inside it, plus the 10,000 of graph_fit_plan.md, every patch of at least 0.1 cm2. None is looked at or removed.

**Arms** (Villa 5a4388f, 30,000 steps, no tracks, no human point collections; umbilicus, outer shell, normals and winding inference in all): nothing added, large graph patches, checked patches.

**Fits.** Seeds 1 to 3 of the last two arms in all three windows, seed 1 of 'nothing added' in the two new ones.

**Main number.** Mean of human arcs, fibres and winding annotations no fit got.

**Claims.**
1. "Worth adding": ahead of 'nothing added' by the usual rule.
2. "As good as checked patches": the difference to 'checked patches', averaged over the three windows, has a 95% interval above -5 points when whole annotations are drawn again (seeds averaged first), and in no single window is the mean difference below -8. Checked patches add about 27 points in the first window, so this allows losing less than a fifth of that.
3. If 2 fails, the pages give the share of the gain that remains.

**Named beside it:** each kind of annotation, because in the first window fibres were lower (24.4 against 29.0). And that PHercParis4's checked patches mostly come from the same kind of tool.

**Also run, without a claim:** the large graph patches together with the healthy unchecked traces, z 9900-10900.
