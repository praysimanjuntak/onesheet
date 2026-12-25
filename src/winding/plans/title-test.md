# The title of PHerc. 139 on a surface nobody touched

Written 25 December 2026, 17:05 WIB, before any patch, count or fit of this region was looked at.

**Why.** PHerc. 139 is the scroll whose title made the news in June 2026: Philodemus, On Gods, Book 8. The team read it on a surface that people had traced. If two commands and a spiral fit lead to the same words, the recipe is good enough to read with.

**Seen so far.** The team's title segment (title_2026042222) and its published ink map. In the scan of the tracks (20250728140407) it lies at z 9107 to 10812. Nothing of ours there.

**Input.** `grow_patches.py PHerc0139 9000 10900 title --count 10000` and `link_windings.py title`, as in v0.20, with their defaults. If fewer than 10,000 patches can be grown, all of them. No patch is looked at or removed, and the title segment is given to nothing.

**Fit.** Villa 5a4388f, 30,000 steps, seed 1, z 9000 to 10900, the settings of arm GL. Umbilicus and outer shell as in the fits of PHerc0139 z 4500 to 6000, surface normals from the public surface prediction. No winding inference, because none exists there. If the fit fails for technical reasons it is run again. If it runs through, it counts.

**Claims.**
1. "The title lies on one sheet of the fit": at least 90% of the title segment's vertices have a winding coordinate within 0.45 of the same whole winding.
2. "The same words": Reader V5 (Domenico Russo, weights as released, default settings) reads the team's surface and the fit's surface in the same scan. Each pixel of the team's map is paired with the nearest point of the fit's winding. The two maps correlate at 0.5 or more, and more than with either neighbouring winding of the fit.

**Shown whatever comes out:** both maps side by side, the distance between the two surfaces, and the share of the title that the patches alone cover.

**Control.** If Reader V5 does not show the title on the team's own surface in this scan, claim 2 says nothing and the page says so. Then the same is done with the team's 2.4 um scan.
