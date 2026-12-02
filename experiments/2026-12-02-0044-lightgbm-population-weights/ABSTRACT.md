We expected LightGBM to look worse once test people are weighted to match US adults, because the panel is young and the model learns mostly from young shoppers.
On all 2,223 test people weighted Brier was 0.085 against 0.083 unweighted (paired difference +0.002, interval -0.003 to +0.006), so the hypothesis (at least 0.005 higher) is inconclusive; the +0.008 seen on 500 people was mostly noise.
Category share error did rise clearly (+0.003, interval +0.0003 to +0.008): the model gets the population's category mix a bit more wrong than the panel's.
Weighting cuts the effective sample to about a third, so per-person scores barely move while intervals widen; keep scoring unweighted and report weighted share error alongside.
Caveat: the hypothesis came from a trial on 500 test people, which breaks the rule that trials use open people only; it was not blind, and it used the sample-dependent category_buyer_share (see the fixed node 1112, also inconclusive).
