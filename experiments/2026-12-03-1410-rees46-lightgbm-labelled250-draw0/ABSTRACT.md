On REES46 (cutoff 1 Nov 2019) we expected LightGBM trained on only 250 labelled open people (draw 0) to be about 0.0004 worse than with all 2,514 (0741), with far fewer positive cells; the run.py rule allows 0.001 worse.
On all test people Brier is 0.0059, +0.0002 [-0.0001, +0.0004] against 0741: held (the 0.001 bar is loose for a 0.0064 base rate). Ranking drops: AUC per category -0.149 [-0.248, -0.071], DSC -0.0003 [-0.0005, -0.0001].
Against persistence 0742, which needs no labels: Brier +0.0003 [+0.0001, +0.0005], AUC per category -0.130 [-0.189, -0.069]: LightGBM on few labels is worse than persistence.
All answers cached; run with no key; 0 USD new.

One draw is not a result: the interval above resamples test people only, not the choice of the 250 labelled people. Only one draw was run here and no REES46 node has more than one, so the spread across label draws is unknown (on Amazon the across-draw sd was 1.5 to 5 times the people half-width).
