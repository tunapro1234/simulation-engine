We expected LightGBM trained on the labels of only 25 open people (draw 2, the same people the calibrated LLM node of this n and draw fits on) instead of all 2,298 to be no more than 0.001 worse than 1110, knowing that so few labels would likely cost more (M2, data efficiency: the 'no worse than' line).
On all 2,223 test people Brier was 0.1012, +0.0183 [+0.0170, +0.0197] against 1110: the hypothesis failed.
With the same 25 labelled people the calibrated LLM scored 0.0837 (node 0620), so the LLM is 0.0175 better at this draw.
Over the 5 draws at n = 25, LightGBM averages 0.1049 and the calibrated LLM 0.0849 (all labels: 1110 0.0829, 1536 0.0832): LightGBM needs its labels, the LLM's calibrator hardly does. Cost 0 USD (all answers cached, no key).
