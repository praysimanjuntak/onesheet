# Which unchecked traces can be trusted whole?

Written 24 December 2026, 14:43 WIB, before the first fit in z 8000-9000 has run.

**Score.** The share of a trace's quads that OneSheet's released cutter keeps (v0.18, every setting as released). 1 means nothing was cut away. Below, "health".

**Seen so far, after the fact** (z 13400-14400, judge: the fit 'checked, no tracks', seed 1, which never saw these traces; 4,360 traces with at least 20 quads there): pairs more than half a winding apart 16.0% over all traces, 5.8% over the 2,219 with health 0.8 or more, 25% to 39% below 0.5. AUC 0.81 for telling traces with more than 5% wrong pairs from the others.

**Fresh test.** The same in z 8000-9000 with the fit 'checked, no tracks', seed 1, as soon as it is done. Health is taken over the part of a trace inside the window, as above. Traces with fewer than 20 quads there are left out. Pairs as in fit_judge.py ("apart"), traces weighed by the square root of their size, as Villa's fitter draws them.

**Passes if both hold:**
1. Traces with health 0.8 or more have at most half the wrong pairs of all traces, and drawing trace families again (4,000 times) leaves the difference below zero in 97.5% of draws.
2. AUC of at least 0.75 for telling traces with more than 5% wrong pairs from the others.

**If the fit itself is off** (its winding count more than 5% off on human points, or more than 3% of pairs apart inside checked patches), the test counts as not judged, and the page says so.

**Then published:** a list of all 40,782 unchecked traces with their health, whether the test passes or not, with the result beside it.
