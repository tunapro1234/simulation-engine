We expected the calibrated Haiku 5.5 (0743's setup) with its calibration fitted on only 500 labelled open people (draw 0) instead of all to lose little (run.py bar: no more than 0.001 worse than 0743); answers are 0743's, cached, 0 USD.
On all test people Brier is 0.0056, -0.0000 [-0.0001, -0.0000] against 0743: held; MCB -0.0000 [-0.0001, -0.0000], DSC +0.0000 [-0.0000, +0.0000].
Pre-registered: against LightGBM fitted on the same 500 people (1411), interval below 0: Brier -0.0002 [-0.0005, +0.0001], AUC per category +0.240 [+0.156, +0.329]: failed (level); against persistence 0742, interval contains 0: Brier -0.0000 [-0.0002, +0.0002]: held (level). The LLM ranks far better than both but is level with persistence on Brier.
All answers cached; run with no key; 0 USD new.

One draw is not a result: the interval above resamples test people only, not the choice of the 500 labelled people. Only one draw was run here and no REES46 node has more than one, so the spread across label draws is unknown (on Amazon the across-draw sd was 1.5 to 5 times the people half-width).
