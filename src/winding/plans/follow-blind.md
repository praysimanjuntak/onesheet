# Twelve starting points in PHerc0139, second version of the method

Written 26 December 2026, 17:41 WIB. At this moment none of the twelve has been computed with it, and nobody has scored anything.

**Why a second version.** The first one (blind_starts_plan.md, SHA-256 6ae679d8eb8762f6da424953cf7864528c964d6370fec4aa4b333a90b1ffed35) built the surfaces from the surface tracks alone. At four of the nine starts it had done (3, 5, 8 and 12) it gave no surface, because the sheet leans there. While repairing that I tried it on hand-traced fibres elsewhere in the scroll, and it left them after a few tenths of a millimetre. The tracks jump between the faces of touching sheets. So the method changed. No surface of the first version is sent.

**What I used to build the second one.** The team's hand-traced fibres of PHerc0139 that stay more than 1,000 voxels (9.4 mm) away from every one of the twelve points on their whole length, 268 of 620. 132 practice starts on them, at most one per fibre and window. All settings were chosen on 48 of these (and on a first 24 others). The other 84 are untouched. I have not looked at any fibre that comes near the twelve points, nor at AnonymousCat's patches. I did look at the CT around 1, 3, 4, 7, 11 and 12, with surfaces of the first version.

**The method.** fuse.py starts at the point and reads the papyrus layers in the CT (scan 20260102150214, 9.6 um level). It flattens the CT along the surface found so far, reads what slope is left and how far neighbouring depth profiles are shifted against each other, corrects the surface and widens the circle, up to 2.2 mm. Links that no smooth surface can satisfy lose their say. This runs six times with different settings (settings.json), and the surface is the median of the six. No surface track, no winding count and no trained model goes into it.

SHA-256: fuse.py 9f60e92b942f27f6635f00d102609d92645b0246d7c7a017147cffc83d8c4f37, layer.py f59164117e7369f320494ebec582440d3f722333797e1265448d852ec8b18693, settings.json 61f8ba152244beafcf33435b73393db2a097691466cc3ebbe853257d2409ac9d, twelve.py 23aedd2bb1a1c68f86513668102cee3762df8d5941d9756716dd9b0c1bbb1034, held.py 3125957abab6c0cc09c5ac5328d132b796b7b48e08f4a6134a2d35a5a9be8cc4.

**When I trust a surface.** Within 1 mm of the point, the six runs lie within 3 voxels of their median at 90% of the places or more. On the 48 tuning starts that was true for 26.

**What the tuning starts gave** (the judge's rule: off where the surface is more than 4.5 voxels of the 9.4 um scan away from the fibre, both directions counted): first loss after 1.64 mm in the median, 39% of the walks reach 2 mm. Trusted: 2.17 mm and 56%. Not trusted: 0.87 mm and 18%.

**Claims for the 84 untouched practice starts.**
1. The median walk lasts at least 1.2 mm.
2. Of the trusted starts at least 45% of the walks reach 2 mm.
3. Trusted starts reach 2 mm more often than the others, with the 95% interval of the difference (4,000 draws of whole fibres) above 0.

**Claim for the twelve.** The surfaces I trust stay on the fibre longer than those I do not.

Everything gets published, whichever way it comes out.
