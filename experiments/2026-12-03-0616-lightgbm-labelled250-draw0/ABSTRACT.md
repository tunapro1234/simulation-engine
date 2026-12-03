We expected LightGBM trained on the labels of only 250 open people (draw 0, the same people the calibrated LLM node of this n and draw fits on) instead of all 2,298 to be no more than 0.001 worse than 1110, knowing that so few labels would likely cost more (M2, data efficiency: the 'no worse than' line).
On all 2,223 test people Brier was 0.0868, +0.0039 [+0.0033, +0.0045] against 1110: the hypothesis failed.
With the same 250 labelled people the calibrated LLM scored 0.0836 (node 0633), so the LLM is 0.0032 better at this draw.
Over the 1 draw at n = 250, LightGBM averages 0.0868 and the calibrated LLM 0.0836 (all labels: 1110 0.0829, 1536 0.0832): LightGBM needs its labels, the LLM's calibrator hardly does. Cost 0 USD (all answers cached, no key).

One draw is not a result: the interval above resamples test people only, not the choice of the 250 labelled people, and label draws move Brier more. Only one draw was run here, so the spread at n = 250 is unknown; at n = 100 the 5 draws of LightGBM had Brier sd 0.0015 against a people half-width of about 0.0010.
