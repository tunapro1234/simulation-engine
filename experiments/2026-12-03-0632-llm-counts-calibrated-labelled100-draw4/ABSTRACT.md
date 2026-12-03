We expected 1536's calibrated LLM (Haiku, counts persona) with its calibrator fitted on only 100 open people (draw 4, the same people the LightGBM node of this n and draw trains on) instead of all 2,298 to be no more than 0.001 worse than 1536, because the calibrator has few parameters and the answers themselves need no labels.
On all 2,223 test people Brier was 0.0841, +0.0008 [+0.0007, +0.0010] against 1536: the hypothesis inconclusive.
With the same 100 labelled people the LightGBM scored 0.0940 (node 0615), so the LLM is 0.0099 better at this draw.
Over the 5 draws at n = 100, LightGBM averages 0.0927 and the calibrated LLM 0.0840 (all labels: 1110 0.0829, 1536 0.0832): LightGBM needs its labels, the LLM's calibrator hardly does. Cost 0 USD (all answers cached, no key).

One draw is not a result: the interval above resamples test people only, not the choice of the 100 labelled people, and label draws move Brier more. Across the 5 draws at n = 100 (0628-0632) calibrated Haiku scored Brier 0.0836 to 0.0847 (sd 0.0005, against a people half-width of about 0.0002); verdicts: 3 held, 1 failed, 1 inconclusive.
