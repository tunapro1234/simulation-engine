We expected 1536's calibrated LLM (Haiku, counts persona) with its calibrator fitted on only 50 open people (draw 4, the same people the LightGBM node of this n and draw trains on) instead of all 2,298 to be no more than 0.001 worse than 1536, because the calibrator has few parameters and the answers themselves need no labels.
On all 2,223 test people Brier was 0.0843, +0.0010 [+0.0008, +0.0012] against 1536: the hypothesis inconclusive.
With the same 50 labelled people the LightGBM scored 0.0994 (node 0610), so the LLM is 0.0151 better at this draw.
Over the 5 draws at n = 50, LightGBM averages 0.0977 and the calibrated LLM 0.0844 (all labels: 1110 0.0829, 1536 0.0832): LightGBM needs its labels, the LLM's calibrator hardly does. Cost 0 USD (all answers cached, no key).

One draw is not a result: the interval above resamples test people only, not the choice of the 50 labelled people, and label draws move Brier more. Across the 5 draws at n = 50 (0623-0627) calibrated Haiku scored Brier 0.0837 to 0.0862 (sd 0.0010, against a people half-width of about 0.0002); verdicts: 3 held, 1 failed, 1 inconclusive.
