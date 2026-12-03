We expected the calibrated Haiku 5.5 (0743's setup) with its calibration fitted on only 250 labelled open people (draw 0) instead of all to lose little (run.py bar: no more than 0.001 worse than 0743); answers are 0743's, cached, 0 USD.
On all test people Brier is 0.0055, -0.0001 [-0.0002, -0.0001] against 0743: held; MCB -0.0001 [-0.0002, -0.0001], DSC -0.0000 [-0.0000, +0.0000].
Pre-registered: against LightGBM fitted on the same 250 people (1410), interval below 0: Brier -0.0004 [-0.0007, -0.0001], AUC per category +0.309 [+0.223, +0.403]: held; against persistence 0742, interval contains 0: Brier -0.0001 [-0.0003, +0.0001]: held (level). The LLM ranks far better than both but is level with persistence on Brier.
All answers cached; run with no key; 0 USD new.

One draw is not a result: the interval above resamples test people only, not the choice of the 250 labelled people. Only one draw was run here and no REES46 node has more than one, so the spread across label draws is unknown (on Amazon the across-draw sd was 1.5 to 5 times the people half-width).
