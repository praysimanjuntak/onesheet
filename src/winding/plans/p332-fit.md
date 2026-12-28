# Does a spiral fit of PHerc0332 get better with grown patches and counted windings?

Written 26 December 2026, 12:12 WIB, before the first of these fits.

**Question.** On PHercParis4 the two commands (grow_patches.py, link_windings.py) lifted a fit by 9 points on human marks, on PHerc0139 the counted windings changed nothing. PHerc0332 is the scroll the team fits itself, and it has a judge of its own: 51 lines traced by hand, each on one sheet for about three turns, and the team's scorer for them.

**Fits.** Both cover z 1820 to 4450, the height of all 51 lines, and run in two stages of 10,000 and 15,000 steps with the settings of my public recipe of November (windcon, experiments/annotation_free: tracks without the core, normals, the team's winding model on rays). No human work on this scroll goes in except the axis, the winding sense and the radius of the core.
- P332R: the recipe as it is.
- P332RGL: the same, plus the patches of grow_patches.py that link_windings.py keeps, plus the winding steps it counts, and every track kept.
Runner p332_fit.sh, SHA-256 9f55ec4d5d06c9aa48f6611f9138bd2d724606adf319a6bf5b643bbe16b7de64. Seed 1 for both. If there is time, seed 2 for both.

**Judge.** The team's own slice_eval.py on the 51 lines, unchanged: the share of points within a quarter (f025) and within half a winding (f05) of the median of their line, and jumps per 1,000 points.

**Seen before this plan.** The published scores of whole-scroll fits: the team's FR20 59.99 and 60.04% (f025), 88.03 and 88.00% (f05), 1.06 and 1.12 jumps. My recipe 57.0 and 85.1%, 1.20 jumps. Also the count alone on 28 of the lines, 89.7% right where a track lies nearby.

**Claims.**
1. P332RGL has a higher f05 than P332R, by 1 point or more.
2. P332RGL has a higher f025 than P332R.
3. P332RGL reaches FR20's f05 of 88.03%.

**Limits, fixed now.** One seed each, the team puts the noise between seeds at 0.2 points on the whole scroll and 0.8 in a window. A window gets more steps per slice than a whole scroll, so a lead over FR20 is not a like-for-like comparison. P332R shows how much of it comes from that. The team's 597 held-back patches come from the same grower and tracks as ours, so they are no judge here.

Everything gets published, whichever way it comes out.

---

Added on 27 December, after the result. The fingerprint in [the list](../plan-hashes.txt) belongs to the first 23 lines, up to "whichever way it comes out". Both fits ran as planned, seed 1 only. The second one was cut off in the evening, when the computer went off, and went on from its own save the next day. Its patches come from grow332b.sh. The outcome stands in [the page](../../../docs/unwrapping.md#evidence-from-fits), every line in [p332-fit.json](../../../results/p332-fit.json).
