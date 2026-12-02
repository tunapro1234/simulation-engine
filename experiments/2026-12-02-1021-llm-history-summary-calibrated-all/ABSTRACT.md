We expected a two-parameter calibration, fitted on 500 open people at a fake cutoff, to cut Haiku's Brier with the history summary by at least 0.004, to about 0.087, still short of LightGBM's 0.083.
Brier fell from 0.0927 to 0.0893 (-0.0034 [-0.0040, -0.0028]) and the mean prediction from 0.15 to 0.112, right at the true rate; accuracy rose to 0.892.
The gain is real but smaller than the 0.004 I set, so the verdict is inconclusive; the level was fixed, the ordering was not.
Calibrated Haiku now beats calibrated base-model text (0.0929) but not LightGBM; better ordering needs a better reader of the history (a larger model, see 1022).
