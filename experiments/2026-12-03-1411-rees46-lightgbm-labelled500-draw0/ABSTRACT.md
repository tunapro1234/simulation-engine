On REES46 (cutoff 1 Nov 2019) we expected LightGBM trained on only 500 labelled open people (draw 0) to be about 0.0004 worse than with all 2,514 (0741), with far fewer positive cells; the run.py rule allows 0.001 worse.
On all test people Brier is 0.0058, +0.0000 [-0.0002, +0.0003] against 0741: held (the 0.001 bar is loose for a 0.0064 base rate). Ranking drops: AUC per category -0.080 [-0.187, +0.013], DSC -0.0001 [-0.0003, +0.0000].
Against persistence 0742, which needs no labels: Brier +0.0002 [-0.0000, +0.0004], AUC per category -0.061 [-0.124, +0.000]: LightGBM on few labels is worse than persistence.
All answers cached; run with no key; 0 USD new.

One draw is not a result: the interval above resamples test people only, not the choice of the 500 labelled people. Only one draw was run here and no REES46 node has more than one, so the spread across label draws is unknown (on Amazon the across-draw sd was 1.5 to 5 times the people half-width).
