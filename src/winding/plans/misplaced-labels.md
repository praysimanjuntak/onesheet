# Do misplaced training labels move the ink on scrolls a reader has never seen?

Written 27 December 2026, 17:14 WIB, after a pilot and before the test.

**Why.** Giovanni Pellerano (Rectina) wrote on 22 December: "if you train on misplaced labels, the model seems to end drawing misplaced letters, as well on new scrolls". Many public labels lay about 7.4 pixels too far down and right, because of an old bug in the label export ([Villa issue 2243](https://github.com/ScrollPrize/villa/issues/2243)). My page shows that Reader V3 draws its ink 1.95 pixels too far down and 1.98 too far right, and Rectina M6, whose labels Giovanni had put right, does not. That fits, but it proves no cause: the two readers differ in many other things. Here only the place of the labels differs.

**The experiment.** misplaced.py takes Rectina M6 as released and trains it on: 400 steps of 4 crops, 256 x 256 pixels, learning rate 3e-5. Fold A trains on PHerc0841 and PHerc0846B and tests on PHerc1447 and PHerc0306B, fold B the other way round. None of the four is in M6's training list, so every tested scroll is new. Five arms:

| Arm | Training blocks (512 x 512 px) whose labels are moved 7 px down and right | Crops turned and flipped at random |
|---|---|---|
| 0 | none | no |
| 50 | half | no |
| 100 | all | no |
| 0 turned | none | yes |
| 100 turned | all | yes |

Two seeds each, 20 readers. Within a seed all arms see the same crops in the same order. M6 is tested as released, too. If the computer has to be switched off, seed 0 alone counts, it is trained first.

**Measure.** The test that is already on the page (src/bench/placement.py): a tile is read upright and upside down, the second result is turned back, and half the shift between the two is how far the reader draws from the true place, along the image axes. No label is used for it. Up to 24 tiles of 384 pixels per window, the median over a scroll, the mean of the two test scrolls, the mean of the seeds.

**Seen before.**
- A first design failed in its pilot: small readers trained from nothing on two scrolls saw no ink on new ones, so nothing could be measured with them.
- The measure works: on made-up papyrus a planted shift of 7 pixels came out as 7.10 down and 7.09 right, no shift as -0.01 and +0.09 (check_measure.py).
- Pilot, fold A, seed 99, down / right: M6 as released +0.1 / +0.2. Rate 1e-4, 200 steps: arm 0 -1.4 / -0.4, arm 100 -0.3 / +1.6. Rate 1e-4, 400 steps: -3.9 / -1.0 and -0.5 / +2.8. Rate 3e-5, 400 steps: -3.7 / +0.1 and +1.1 / +4.9. The last one harms the reader least (average precision 0.74 and 0.72 on the new scrolls, 0.81 as released, 0.69 to 0.70 at 1e-4), so I take it.
- **Arm 0 draws too high, although nothing was moved.** So I looked where the published labels of the eight windows lie: label_place.py slides M6's map over them. In fold A's training scrolls the labels lie 4.4 pixels above and 0.8 left of the ink that M6 draws, in fold B's 1.2 below and 0.3 right (weighted as the training draws them; the quarters of a window differ by several pixels).

**Claims.**
1. Moved labels move the ink on new scrolls: arm 100 draws at least 3.5 pixels further down and at least 3.5 further right than arm 0, in both folds.
2. The more labels are moved, the further: 0 < 50 < 100 for the mean of both directions, in both folds.
3. Turning the crops undoes it: "100 turned" and "0 turned" differ by at most 1 pixel in each direction, in both folds.
4. A reader copies real errors, too: arm 0 draws at least 3 pixels further down in fold B, where the published labels lie 1.2 pixels too low, than in fold A, where they lie 4.4 too high.

Also reported, without a claim: average precision and the share of blank papyrus called ink where 80% of the ink is found, on the new scrolls, with the labels as published.

**Limits, fixed now.** Four scrolls, two of them for training at a time, a planted error of whole pixels, a short training. The windows are test data of OneSheet Bench. These readers answer this one question and are not published as readers.

Script misplaced.py, SHA-256 e2f607ce0fae8935f6ecfe1e1ae70c501b1f8ae23fd374b88a2f8bd4e2881f19.

Everything gets published, whichever way it comes out.
