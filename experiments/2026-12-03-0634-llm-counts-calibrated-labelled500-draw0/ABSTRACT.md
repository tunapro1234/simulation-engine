We expected 1536's calibrated LLM (Haiku, counts persona) with its calibrator fitted on only 500 open people (draw 0, the same people the LightGBM node of this n and draw trains on) instead of all 2,298 to be no more than 0.001 worse than 1536, because the calibrator has few parameters and the answers themselves need no labels.
On all 2,223 test people Brier was 0.0833, +0.0001 [+0.0000, +0.0002] against 1536: the hypothesis held.
With the same 500 labelled people the LightGBM scored 0.0852 (node 0617), so the LLM is 0.0018 better at this draw.
Over the 1 draw at n = 500, LightGBM averages 0.0852 and the calibrated LLM 0.0833 (all labels: 1110 0.0829, 1536 0.0832): LightGBM needs its labels, the LLM's calibrator hardly does. Cost 0 USD (all answers cached, no key).

One draw is not a result: the interval above resamples test people only, not the choice of the 500 labelled people, and label draws move Brier more. Only one draw was run here, so the spread at n = 500 is unknown; at n = 100 the 5 draws of calibrated Haiku had Brier sd 0.0005 against a people half-width of about 0.0002.
