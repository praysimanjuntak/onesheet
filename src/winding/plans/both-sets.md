# Both sets of patches together, numbered by finished windings

Written 28 December 2026, 06:12 WIB, before any fit with both sets was started.

**Why.** Three things that anybody can download now each reach about the same height on the hidden points of PHercParis4 (z 9900-10900, 13400-14400, 8000-9000): the patches of OneSheet's two commands 74.5% in the mean, the same patches numbered by sheetwalk's finished windings 74.5%, samvsn's patches numbered by sheetwalk 76.5% (his fits). samvsn put both sets together with his own count and got 70.6% and 81.3% in the first two regions, better than either set alone. Nobody has given both sets the finished numbers. A team that fits this scroll would want to know whether it should simply take everything.

**Fits, arm UW.** One for each region, 30,000 steps, seed 1, the settings of the two commands.
- Patches: every patch the two commands keep, and every patch of samvsn's input WK (his release spiral-v1, PHercParis4_windows.zip; WK is the one that reached 70.6, 80.8 and 78.0%), all as they are.
- Winding steps: link_windings.py --windings with sheetwalk's windings (scrolls-1.1.0) over both sets at once.
- The rest as in every row before: umbilicus, outer shell, normals, winding inference of the team.

**Claims.**
1. UW is ahead of arm S (our patches alone with the same numbers) in the mean of the three regions, and the pooled 95% interval lies above zero.
2. The mean of UW is above samvsn's 76.5%. His fits ran on another machine, so this compares two numbers and has no interval.

If claim 1 holds, the page recommends both sets together and says whose they are. If it fails, the page says that adding the other set brings nothing measurable. Either way the numbers of all three regions are published.

**Known beforehand.** sheetwalk's weights were chosen on slices 8,448 to 11,520 of this scroll, so only the second region is free of that. The level fibre strips added to our patches (arm BS) gave +1.9 points over S in the first region (0.1 to 3.6); the other two regions are still running.
