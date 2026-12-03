We expected LightGBM trained on the labels of only 25 open people (draw 4, the same people the calibrated LLM node of this n and draw fits on) instead of all 2,298 to be no more than 0.001 worse than 1110, knowing that so few labels would likely cost more (M2, data efficiency: the 'no worse than' line).
On all 2,223 test people Brier was 0.1103, +0.0274 [+0.0259, +0.0290] against 1110: the hypothesis failed.
With the same 25 labelled people the calibrated LLM scored 0.0867 (node 0622), so the LLM is 0.0236 better at this draw.
Over the 5 draws at n = 25, LightGBM averages 0.1049 and the calibrated LLM 0.0849 (all labels: 1110 0.0829, 1536 0.0832): LightGBM needs its labels, the LLM's calibrator hardly does. Cost 0 USD (all answers cached, no key).

One draw is not a result: the interval above resamples test people only, not the choice of the 25 labelled people, and label draws move Brier more. Across the 5 draws at n = 25 (0601-0605) LightGBM scored Brier 0.0982 to 0.1103 (sd 0.0051, against a people half-width of about 0.0014); verdicts: 5 failed.
