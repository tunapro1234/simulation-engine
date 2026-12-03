We expected the calibrated Opus 5.5 (0722's setup) with its calibration fitted on only 100 labelled open people (draw 3) instead of all to lose little (run.py bar: no more than 0.001 worse than 0722); answers are 0722's, cached, 0 USD.
On all test people Brier is 0.0832, +0.0011 [+0.0009, +0.0013] against 0722: inconclusive; MCB +0.0006 [+0.0004, +0.0008], DSC -0.0005 [-0.0007, -0.0004].
Pre-registered check against LightGBM trained on all 2,298 labelled people (1110), match = upper end at most +0.0005: Brier +0.0002 [-0.0003, +0.0007], DSC +0.0005 [+0.0001, +0.0010], AUC per category +0.0069 [+0.0027, +0.0113]: no match (omega-verification, verification/m3.py).
Across the M3 grid Opus matches or beats LightGBM-all from 100 labels on 4 of 5 draws and beats it from 250 on; Haiku does not match even with 1,000 (1400) or all labels (1536).
All answers cached; run with no key; 0 USD new.

One draw is not a result: the interval above resamples test people only, not the choice of the 100 labelled people, and label draws move Brier more. Across the 5 draws at n = 100 (1401-1405) calibrated Opus scored Brier 0.0823 to 0.0832 (sd 0.0004, against a people half-width of about 0.0002); verdicts: 4 held, 1 inconclusive.
