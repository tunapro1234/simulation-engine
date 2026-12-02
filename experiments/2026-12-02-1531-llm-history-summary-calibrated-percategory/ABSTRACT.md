We expected one Platt fit per category, pulled toward the pooled fit, to beat one fit for all categories by about 0.0015, because the LLM's level is likely off by different amounts per category.
It did better than that: Brier fell from 0.0893 to 0.0869 (-0.0024 [-0.0027, -0.0021] against 1530), accuracy rose to 0.893 and the category share error fell from 0.034 to 0.008; the hypothesis (at least -0.001) held.
The pull toward the pooled fit was chosen by 5-fold cross-validation over open people (strength 10, the second weakest of five); the answers are the same as 1530's, so there was no new API cost.
Per-category calibration is the new base for the other calibrators; the next step mixes in the person's own past rate (1532).
