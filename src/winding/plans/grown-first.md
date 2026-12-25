# How far does a spiral fit get without any human work?

Written 24 December 2026, 16:00 WIB, before the first fit with graph patches.

**Why.** Most scrolls have no checked patches. Villa's grow_track_graph.py grows patches from surface tracks on the processor, and the tutorial says they can be used like checked ones. Nobody has published how clean they are or what they do in a fit.

**Seen so far.** 243 graph patches from random seeds in z 13400-14400, judged by the fit 'checked, no tracks', seed 1: 1.4% of the point pairs more than half a winding apart. Unchecked auto-grown traces there: 16.0%. Patches people checked, which trained that fit: 0.8%.

**Input.** 10,000 seeds per window, drawn at random (seed 1) from the longest tenth of the published tracks that lie wholly inside it. Tool settings as shipped in Villa 5a4388f. Every patch it writes is used, none is looked at or removed.

**Arms** (Villa 5a4388f, 30,000 steps, no tracks, no human point collections): 'none' (umbilicus, outer shell, normals, winding inference), 'graph patches' (the same plus these patches), and from earlier fits 'as published' and 'cut' (the unchecked auto-grown traces) and 'checked, no tracks' (human-checked patches).

**Main number.** Mean of human arcs, human fibres and human winding annotations. In z 9900-10900 it is so far, three seeds each: none 28.5, unchecked traces 46.7, the same cut 48.3, checked patches 55.5.

**Rule.** Graph patches are called worth adding where nothing is checked if they beat 'none' by the usual rule (ahead in every seed, mean gain above the largest spread between seeds) in z 9900-10900 and z 13400-14400. They are called better than unchecked auto-grown traces only if they beat 'as published' the same way in z 9900-10900. Intervals from drawing whole annotations again are shown beside.

**Caution.** The checked patches of this scroll were mostly grown by the same kind of tool ('band-seed') before people reviewed them, and the outer shell and umbilicus are human inputs that every arm gets.
