We expected 1536's calibrated LLM (Haiku, counts persona) with its calibrator fitted on only 250 open people (draw 0, the same people the LightGBM node of this n and draw trains on) instead of all 2,298 to be no more than 0.001 worse than 1536, because the calibrator has few parameters and the answers themselves need no labels.
On all 2,223 test people Brier was 0.0836, +0.0004 [+0.0003, +0.0005] against 1536: the hypothesis held.
With the same 250 labelled people the LightGBM scored 0.0868 (node 0616), so the LLM is 0.0032 better at this draw.
Over the 1 draw at n = 250, LightGBM averages 0.0868 and the calibrated LLM 0.0836 (all labels: 1110 0.0829, 1536 0.0832): LightGBM needs its labels, the LLM's calibrator hardly does. Cost 0 USD (all answers cached, no key).

One draw is not a result: the interval above resamples test people only, not the choice of the 250 labelled people, and label draws move Brier more. Only one draw was run here, so the spread at n = 250 is unknown; at n = 100 the 5 draws of calibrated Haiku had Brier sd 0.0005 against a people half-width of about 0.0002.
