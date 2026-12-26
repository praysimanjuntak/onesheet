# The winding count on traces it did not grow

Written on 26 December 2026, after a look at one region of PHercParis4 (z 9900 to 10900) and before I counted or judged any trace in the other two (z 13400 to 14400 and z 8000 to 9000).

`link_windings.py` was made for patches grown from the surface tracks. Here it gets the unchecked auto-grown traces of the PHercParis4 dataset, which came from another tool. For every trace I note

- `agree`: the share of its vertices near a track that lie on one winding. The count passes a trace with at least 95% and at least 30 such vertices, as in the tool.
- `seen`: the share of all its vertices that have a track nearby, within 4 voxels.

The judge is the spiral fit whose only patches are the checked ones, seed 1. It never saw these traces. A trace is bad if more than 5% of its point pairs lie on different sheets of that fit. `health` is the share OneSheet's cutter keeps, from `trace-health.csv` of v0.19.

In the first region: 4,120 traces, 30.8% wrong pairs. `agree` finds the bad ones better than `health` (AUC 0.85 against 0.79). Healthy traces (0.8 or more) have 15.1%, those that also pass the count 12.4%. Among the traces that pass the count it is 13.8% with `seen` at 70% or more and about 25% below.

Claims, each for both other regions:

1. `agree` finds the bad traces better than `health`: a higher AUC.
2. Healthy traces that also pass the count have fewer wrong pairs than all healthy traces. The 95% interval of the difference, drawing traces again, stays below zero.
3. Among the traces that pass the count, those with `seen` at 70% or more have at most two thirds of the wrong pairs of the others.
