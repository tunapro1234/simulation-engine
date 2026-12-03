We expected LightGBM trained on the labels of only 50 open people (draw 1, the same people the calibrated LLM node of this n and draw fits on) instead of all 2,298 to be no more than 0.001 worse than 1110, knowing that so few labels would likely cost more (M2, data efficiency: the 'no worse than' line).
On all 2,223 test people Brier was 0.0967, +0.0137 [+0.0127, +0.0148] against 1110: the hypothesis failed.
With the same 50 labelled people the calibrated LLM scored 0.0837 (node 0624), so the LLM is 0.0130 better at this draw.
Over the 5 draws at n = 50, LightGBM averages 0.0977 and the calibrated LLM 0.0844 (all labels: 1110 0.0829, 1536 0.0832): LightGBM needs its labels, the LLM's calibrator hardly does. Cost 0 USD (all answers cached, no key).
