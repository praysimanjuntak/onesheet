# Second test with a spiral fit as the judge: PHercParis4 z 8000-9000

Written 24 December 2026, 10:10 WIB, before any fit of this window exists and before its traces are cut.

**Why again.** The first test (z 13400-14400, eleventh amendment) failed: 21.1% wrong pairs in the raw traces, 11.6% in the pieces, and I had asked for at most half. Its measure rounded every point to the fit's nearest sheet, so two neighbours count as wrong when the fit runs halfway between them. Afterwards I counted only pairs the fit puts more than half a winding apart: raw 15.9%, tiles 13.3%, pieces 5.6%, patches checked by people 0.7%. That was after the fact, so it needs a fresh window.

**Judge.** The fit of z 8000-9000 with every checked patch and no tracks, 30,000 steps, seed 1 (w3 sparse_V_s1). It never sees an unchecked trace.

**What is judged.** Every unchecked public trace that crosses the window, as published, cut into tiles of 32 by 32, and cut by OneSheet with the released recipe (fit_pieces.clean, nothing changed).

**Measure.** For each patch with at least 20 quads in the window: 400 random pairs of its quads; a pair is wrong when their winding numbers, followed round the scroll along the patch, differ by more than 0.5. Mean over patches, weighted by the square root of their quads, as the fitter draws them. 95% intervals by drawing whole traces (4,000 times, seed 2212).

**Pass.** The pieces have at most half the wrong pairs of the raw traces, and the intervals of the differences to the raw traces and to the tiles are both below zero.

**Also reported.** The first measure (rounded), the area kept, and the same number for the checked patches, which the fit was trained on.

Whatever comes out goes on the page next to the failed first test.
