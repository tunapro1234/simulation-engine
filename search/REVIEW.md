# Reviews of search/ (omega-main)

date | who | verdict | note
---|---|---|---
2026-12-03 | omega-main | approved | fdbb6fc score.py (83 lines): cross-fitted 1536 calibration with the same folds on both sides, labels from history in [fake cutoff, real cutoff), asserts the scored window is absent, paired against counts through gap.py, second block for bought-once cells. Counts against counts gives exactly 0 (owner check). Watch one thing when variants change the answer format (ranks, pairwise, days): the conversion to a probability must be monotone in the model answer and fixed before scoring, or the cross-fit calibrator ends up doing the work.
