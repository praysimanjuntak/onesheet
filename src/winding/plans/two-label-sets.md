# Two sets of labels for the same papyrus: which one makes the better reader?

Written 28 December 2026, before any reader was trained on either set.

**Why.** Giovanni Pellerano published his corrected ink labels today ([data](https://huggingface.co/datasets/evilaliv3/vesuvius-supervised-labels), [article](https://github.com/evilaliv3/vesuvius-challenge/tree/main/results/b97b102d-misplaced-ink-labels)). Of 87 training segments 59 sat about 10 pixels off, and he moved them. His article says that nobody has trained the same reader on both sets yet, so it makes no claim that the corrected labels make a better reader. My own test of 27 December used a planted error. This one uses the real one.

**The data.** 64 blocks of 512 x 512 pixels from each of the five scrolls whose labels he moved (PHerc0139, 0814, 0009B, 0500P2, 0343P), drawn by lot among the blocks where both sets supervise at least half and call at least 2% ink. Each block with both labels: as Domenico Russo published them (reader-v2-labels), and as corrected. make_blocks.py, seed 2026.

**The experiment.** real_labels.py. Two released readers go on training for 400 steps of 4 crops, 256 x 256 pixels, learning rate 3e-5, crops not turned, as in the test of 27 December. Reader V3 had learned from the published labels, Rectina M6 from the corrected ones. Each is trained on once with the published and once with the corrected labels, three seeds each: 12 readers. Within a seed all four see the same crops in the same order.

**The test.** The eight windows of OneSheet Bench, four scrolls that neither reader has seen (PHerc0841, 1447, 0306B, 0846B).
- Place: how far from its true place a reader draws the ink, found by reading every tile upright and upside down. No label is used for it. Median over a scroll, mean of the four scrolls, mean of the seeds, then the length of the arrow.
- Reading: average precision and the share of blank papyrus called ink where 80% of the ink is found, against the labels of the Bench. Also after the map was moved back by the place measured above, so that place and reading stand apart. The labels of the Bench are a few pixels off themselves (up to 4), that blurs this measure.

**Claims.**
1. V3 draws at least 2 pixels closer to the true place after the corrected labels than after the published ones.
2. M6 draws at least 2 pixels further from it after the published labels than after the corrected ones.
3. The corrected labels make the better reader: average precision on the four new scrolls is higher after them, with both starts.

**Limits, fixed now.** A short training on top of released readers, not a training from nothing. Crops are not turned; the readers' own recipes turn some, and turning hides a part of such an error. The labels are maps of another ink model. M6 has seen the corrected labels of these segments before, V3 the published ones.

Known beforehand: in these blocks the published ink lies 7 to 8 pixels lower and 7 to 8 further right than the corrected, in all five scrolls (cross-correlation of the two label maps). 319 blocks from 56 segments; PHerc0343P has only 63. One smoke run of two training steps (seed 98, one window) showed that the script works. V3 as released draws 1.95 pixels too low and 1.98 too far right on the Bench, M6 about 0.1 and 0.2.

Seeds 0, 1 and 2, seed 0 complete first. If the computer has to be switched off, the seeds that are complete count.

Scripts, SHA-256: real_labels.py c608a835627106fdc2fd43cb1ef59849162865384dda985d7cfed356b484ce06, make_blocks.py a39dfcf4ba11383c560a510c3f4ab552dbec8fb5a2a47a390f17f1aa4fab0996, misplaced.py e2f607ce0fae8935f6ecfe1e1ae70c501b1f8ae23fd374b88a2f8bd4e2881f19.

Everything gets published, whichever way it comes out.
