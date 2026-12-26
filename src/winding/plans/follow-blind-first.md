# Twelve starting points in PHerc0139, judged by AndreasHad

Written 26 December 2026, 12:40 WIB.

**The test is not mine.** AndreasHad posted twelve points (contact_starts_139.csv, SHA-256 0f34334b46186881b85afe56df83380c6488aec2f8d91583e42360045666e384) on hand-traced fibres of the team. At each of them a wavy sheet touches the next one, and his own unrolling loses the sheet 1 to 2 mm after the start. He walks along the fibre from the start and calls the patch off where it is more than 4.5 voxels away. He keeps the fibres to himself until AnonymousCat's patches and mine are both in.

**What I do.** The team's public tracks around each point, counted with link_windings.py (Matt Watts' lattice-unroll). Then follow_sheet.py, SHA-256 7e1e072037ddff8add25bc09eebf27ab654a39d652aee421cdff7d8a0680f9d0, builds one surface per point: it spreads from the point over tracks with the sheet's number, fills holes with the shape of the neighbouring sheets, and moves the surface to the depth of the point. Windows: z 4760-6660 (1, 7), 7450-8450 (3), 10420-11420 (2, 10), 11070-12070 (9), 13020-14020 (8), 13756-14756 (5), 15206-16206 (12), 15860-16860 (4), 6766-7766 (11). Number 6 lies below the public tracks. For it I extract tracks myself from the team's surface prediction with Villa's own extractor, z 3285-4385.

**When I trust a surface.** Both must hold, else it is marked "do not trust":
1. OneSheet's cutter (clean_mesh.py as released), which looks at another scan and not at the tracks, keeps at least 80% of the surface as the tracks give it.
2. Within 2.8 mm of the start, at least 50% of the surface has tracks of its own.

**What I have seen.** The CT and my own surfaces at 1, 7 and 11. The method was finished on 1 and 7. At 11 a first try in another window gave a surface the cutter refused. Of the other nine nothing. The fibres are public and I have them on disk for another test (z 4500 to 6000, only as numbers per fibre). I have not looked at any fibre near these points, nor at AnonymousCat's patches.

**Claim.** The surfaces I trust stay on the fibre more often than those I do not.
