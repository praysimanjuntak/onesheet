# Hand-traced fibres as a judge of the winding steps

Written 26 December 2026, 11:29 WIB, before the test.

**Question.** Do the winding numbers of our grown and checked patches agree with fibres people traced by hand? A horizontal fibre runs along one sheet. After one full turn along it, the patch there must have a number exactly one further.

**Judge.** The team's annotators' fibres: dl.ash2txt.org/other/annotators/0332_fibers (255 files) and 0139_fibers (620 files). None of them went into growing, counting or checking.

**Seen before this plan.** A first look at PHerc0332 with only the 3,660 kept patches and all fibres: 90.6% of 79,875 pairs right, 96.5% about one turn apart (7 fibres). Vertical fibres did worse than horizontal ones (mean of the fibres 0.70 against 0.77). They lie on the other side of the sheet, nearer to the next one, so from here on only horizontal fibres count (the team's own tag). Not seen: the left-out patches of PHerc0332, and anything on PHerc0139.

**Fixed.** Script fibre_pairs.py, SHA-256 8f932a45a64a2a48762d4c204ef1cf24803e9f33395bc9c5192b4a1d50e41daa. Windows: PHerc0332 z 6000 to 7000 (factor 0.25) and PHerc0139 z 4500 to 6000 of scan 20250728140407 (the team's transform 20260102150214-to-20250728140407-r2, matrix only). Patches within 4 voxels of a fibre. The direction of the numbers comes from the tool's own count. Intervals: 4,000 draws of whole fibres.

**Claims.**
1. PHerc0139, both patches kept: at least 90% of the pairs right.
2. PHerc0139, both kept, about one turn apart (0.75 to 1.25): at least 90% right. With fewer than 5 fibres it counts as not judged.
3. In both scrolls, pairs with one or two left-out patches are right less often than pairs of kept ones, and the 95% interval of the difference lies above 0.

Everything gets published, whichever way it comes out.
