We expected the calibrated Haiku 5.5 (1536's setup) with its calibration fitted on only 1000 labelled open people (draw 0) instead of all to lose little (run.py bar: no more than 0.001 worse than 1536); answers are 1536's, cached, 0 USD.
On all test people Brier is 0.0833, +0.0000 [-0.0000, +0.0001] against 1536: held; MCB -0.0000 [-0.0001, +0.0001], DSC -0.0000 [-0.0001, +0.0001].
Pre-registered check against LightGBM trained on all 2,298 labelled people (1110), match = upper end at most +0.0005: Brier +0.0003 [-0.0001, +0.0007], DSC -0.0003 [-0.0008, +0.0001], AUC per category -0.0082 [-0.0127, -0.0041]: no match (omega-verification, verification/m3.py).
Haiku with all labels is level with 1110 too (1536); the M3 gain comes from Opus (1401-1408).
All answers cached; run with no key; 0 USD new.

One draw is not a result: the interval above resamples test people only, not the choice of the 1,000 labelled people, and label draws move Brier more. Only one draw was run here, so the spread at n = 1000 is unknown; at n = 100 the 5 draws of calibrated Haiku had Brier sd 0.0005 against a people half-width of about 0.0002.
