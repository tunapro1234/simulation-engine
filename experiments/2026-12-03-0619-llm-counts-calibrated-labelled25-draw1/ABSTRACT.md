We expected 1536's calibrated LLM (Haiku, counts persona) with its calibrator fitted on only 25 open people (draw 1, the same people the LightGBM node of this n and draw trains on) instead of all 2,298 to be no more than 0.001 worse than 1536, because the calibrator has few parameters and the answers themselves need no labels.
On all 2,223 test people Brier was 0.0847, +0.0014 [+0.0012, +0.0017] against 1536: the hypothesis failed.
With the same 25 labelled people the LightGBM scored 0.1061 (node 0602), so the LLM is 0.0214 better at this draw.
Over the 5 draws at n = 25, LightGBM averages 0.1049 and the calibrated LLM 0.0849 (all labels: 1110 0.0829, 1536 0.0832): LightGBM needs its labels, the LLM's calibrator hardly does. Cost 0 USD (all answers cached, no key).

One draw is not a result: the interval above resamples test people only, not the choice of the 25 labelled people, and label draws move Brier more. Across the 5 draws at n = 25 (0618-0622) calibrated Haiku scored Brier 0.0837 to 0.0867 (sd 0.0012, against a people half-width of about 0.0003); verdicts: 2 held, 3 failed.
