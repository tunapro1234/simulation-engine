We expected calibrated Sonnet to beat calibrated Haiku by at least 0.002 Brier on the same 500 test people, if the larger model reads the history better once both are levelled.
Brier went from 0.0888 to 0.0870 (-0.0018 [-0.0030, -0.0006]); the top-10% hit rate rose from 0.371 to 0.393, and calibrated Sonnet equals raw Sonnet (0.0871), so Sonnet was already well levelled.
The gain is real but under 0.002, so the verdict is inconclusive: Sonnet orders people a little better, at ten times the price (4.66 USD here, half of it cached).
Neither model reaches LightGBM on these people (0.0816, top-10% 0.458; node 1100); the next lever is what the history summary tells the model, not the model size.
