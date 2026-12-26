# follow_sheet.py on a second scroll: hand-traced fibres of PHerc0332

Written 26 December 2026, 18:04 WIB, before the test.

**Question.** follow_sheet.py follows a papyrus sheet from a point through the CT. Its settings were chosen on hand-traced fibres of PHerc0139. How long does it stay on the sheet in a scroll it has never seen?

**Judge.** The team's annotators' fibres of PHerc0332 (dl.ash2txt.org/other/annotators/0332_fibers, 255 files). One start on each of 90 fibres drawn by lot, at least 2.3 mm from the fibre's ends (follow-starts-PHerc0332.csv). From there along the fibre both ways. A walk is over where the surface is more than 42 um away from the fibre (4.5 voxels of 9.36 um, AndreasHad's rule from his blind test).

**Fixed.** Scan 20251211183505, level 2 (9.6 um). SHA-256: follow_sheet.py c43f3a4687c9eb608e2b2e99a9b3c3e12c31dcd157355cc83bd0062b95d3fb2c, follow_fibres.py b8e5f294d3986e7c362f8b5c9c67b1caa1e63d47e637aa4856918bfab6744b06, follow-starts-PHerc0332.csv 75b9407765583e507027e52b7e49cd810013703ddc84575f3256c948bc4c978e. The settings are those sealed at 17:41 (0c64ab8e). New since then: a surface now ends where the sheet leaves the block of CT that is read.

**Seen before this plan.** Of the 84 untouched starts in PHerc0139 about half are computed, I saw the first ten or so. Of PHerc0332 I have seen two of these fibres in numbers, with an older method, and none with this one.

**Claims.**
1. The median walk lasts at least 0.8 mm.
2. Starts where the six runs agree (90% or more within 1 mm) reach 2 mm more often than the others, with the 95% interval of the difference (4,000 draws of whole fibres) above 0.

Everything gets published, whichever way it comes out.
