We expected the base model reading the history-summary persona text, calibrated on open people, to beat calibrated purchase counts by at least 0.003 Brier, since the text carries more than counts.
It did not: Brier 0.0936 against 0.0929, slightly worse (+0.0007 [+0.0001, +0.0014]), at the same accuracy.
The hypothesis failed; for a 1.7B base model the plain counts already hold what the summary adds. This is also the alpha = 1 control for attention steering (next node).
