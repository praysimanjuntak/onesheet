# Forty walks that somebody else drew

Written 26 December 2026, 21:20 WIB, before follow_sheet.py has seen any of these places.

**Question.** AndreasHad's blind test had twelve points, all where his own unrolling goes wrong. Is follow_sheet.py also ahead on more places, and on places that a rival has chosen?

**The walks.** AnonymousCat (Papyrus Ridge, github.com/waleed2247/papyrus-ridge-tracer at 554d9be, continuation/contact139/recovery) drew two sets of 20 for a test of his own on 26 December, by a rule he fixed before, and published them with their digests. Each follows a fibre that the team traced by hand in PHerc0139 for 2.24 mm. About 1 mm after the start it passes a place where two published unrollings disagree. I had no part in the choice. I rebuilt the walks with his public recipe: 39 of 40 match his digests bit for bit. One, number 18 of the second set, differs in the last digits, and exactly one candidate gives his digest of the start table.

**The two sides.** Both get the rounded start and the CT of the 9.362 µm scan 20250728140407, nothing else.
- follow_sheet.py as released in v0.21.0, SHA-256 dccabbc5ade192d199912f3daf46af690e875e77830281ae8c3e8335a31fa6f4, no option set.
- His surface.py, SHA-256 5f05e86eb4ed136da21deb0190357e05ee810ca6e17a339917e8e663e5ecb946, the original solver, "base" in his tables. I rebuild its surfaces and check them against his digests.

My scripts, fixed now: test40.py f30bbb0c0b7e06a0ce194a509bb8226607228ecec34c71f1e01d981d8201e7b7, dev.py (reads the CT) 7741b8ba66ead0c78be5483f4d1508bedc1d7bafde1adec2708893f12a3c57f6, score40.py b698c27633a0dc450ef3ed38186258f8fd6bd95518042e89e1367d91cdc11588.

**Judge.** His rule and AndreasHad's: walk along the fibre voxel by voxel, it is over at the first place more than 4.5 voxels (42 µm) from the surface, or where the surface ends. Before ours count, my scorer has to give his 40 published lengths to within 0.02 mm. If it does not, I use his.

**Seen before this plan.**
- His results: 6 of 40 walks reach 2 mm, the length capped at 2 mm is 1.057 mm in the mean, the median 1.03 mm. His later repair step ("recovered"): 7 of 40, 1.083 mm.
- Our tool from 84 starts in the same scan: 1.106 mm in the mean, median 1.08, 21% reach 2 mm. His solver from the same 84 starts, which I ran today to see if the two methods agreeing says where a surface can be trusted: 0.869 mm, median 0.69, 10%.
- No surface of ours from any of the 40 starts. One start (first set, number 18) lies 1.8 mm from a place on which I had chosen settings. The next is 2.4 mm away. For the first 24 practice places I did not keep the positions.

**Claims.**
1. Over all 40 walks the length capped at 2 mm is higher for follow_sheet.py than for his original surfaces, and the 95% interval of the difference (walks drawn again, 10,000 times) lies above zero.
2. More than 6 of the 40 walks reach 2 mm.

Also reported, without a claim: the median, how many reach 1 mm, both sets apart, his "recovered" surfaces, the result without number 18 of the first set, and how often our surface is right where the two methods agree and where they do not.

Everything gets published, whichever way it comes out.
