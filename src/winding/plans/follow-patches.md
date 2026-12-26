# follow_sheet.py against grown patches, from the same places

Written 26 December 2026, 18:07 WIB, before the test.

**Question.** Villa's grower makes patches from the team's surface tracks. follow_sheet.py reads the CT itself. Which of the two stays on the same papyrus longer?

**Judge.** The team's hand-traced fibres of PHerc0139 that pass through z 4500 to 6000 of scan 20250728140407 and stay more than 1,000 voxels away from AndreasHad's twelve blind points.

**Patches.** The 10,000 that grow_patches.py grew there for an earlier test, only those that pass the check of link_windings.py. For every fibre two of them were drawn by lot (patch_walks.py), and a place where the patch lies within 1 voxel of the fibre and goes on for at least 1 mm both ways. 58 places on 30 fibres. So the choice of the places favours the patches.

**Rule.** From each place along the fibre both ways. Off is more than 4.5 voxels of 9.36 um (42 um). Compared: how many walks are still on after 0.5 and 1 mm. Interval: 4,000 draws of whole fibres.

**Fixed.** SHA-256: patch_walks.py 203ea04e6f39ead9ca7277f708b1c098d250ad7923fc918c40052b20bada5b03, compare_walks.py de83f77d82dc1e59309dab8cce24652a53b89f8046a8f649e8f5e27b702ef27b, follow_sheet.py c43f3a4687c9eb608e2b2e99a9b3c3e12c31dcd157355cc83bd0062b95d3fb2c, follow_fibres.py b8e5f294d3986e7c362f8b5c9c67b1caa1e63d47e637aa4856918bfab6744b06, follow-starts-patches.csv 69a273d5aa09781d76faf669e2aee4803494b993a86e4ca47a5053e02746ae9f. That file already holds the walks of the patches. I have not looked at them.

**Seen before this plan.** follow_sheet.py was tuned on 48 starts on fibres of this scroll. Some of these fibres can be among the 30, at other places.

**Claim.** After 1 mm follow_sheet.py is still on the fibre more often than the grown patch, with the 95% interval of the difference above 0.

Everything gets published, whichever way it comes out.
