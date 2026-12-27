# The same 78 places with the start on the fibre

Written 27 December 2026, 17:11 WIB, before follow_sheet.py has seen these starts.

**Why.** The test at Abd Elilah's places has failed (plan 4b22fc7a, answers 0ce4f7e7d193b761ccf688bf4cd7c7e23fbabb3b59f50b4e38e730ffd41a4ac7): follow_sheet.py answers at 51 of 78 and is right at only 28 of them, 55%. I looked for the reason afterwards. The surface goes exactly through P, and beside P the deciding fibre often lies on another sheet: at 49 places it is more than 20 um off the surface. There the tool is right at 12 of 33, at the other places at 16 of 18. In my own hundred places the start always lay on the fibre. So I think that the start decides, but I found this after I had seen the answers.

**The test.** The same 78 places, the same marks, the same command (v0.21.0). Only P moves: to the nearest point of the fibre that decides the place, by start78.py, from the team's fibre stores.

**Claim.** When it answers, it is right at 80% of the places or more.

If the claim holds, the page says: the tool is only as good as its start, and a start taken from two unrollings is often on the wrong sheet. If it fails, the page says that the 87% of my hundred places did not repeat anywhere, and the advice to use it as a referee goes. Either way the page and the entry name the failed test first.

**What I know already.** Which mark each fibre runs to, and the answers from the old starts. Nothing of that goes into the tool.

A place at which the tool stops with an error counts as no answer, unless the reason has nothing to do with the place. Scoring: score78.py, unchanged.

Fixed now: on_fibre.csv abefb495b3fae05bc4ba1a0c7dfc2248255832b51356d12208870073a9075491, start78.py 5a2060711ed44d3587cc765e5a99e5d1ef1c6018ef6155d83df04be7847256b5, score78.py 6cef483c204edc8be29e1ae356bead6a257d54dc35c69c54a45aa0204a280dba.
