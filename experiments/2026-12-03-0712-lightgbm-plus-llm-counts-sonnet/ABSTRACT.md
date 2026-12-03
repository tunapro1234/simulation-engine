We expected the LLM feature from Sonnet 5.5 instead of Haiku in 1544's stacking (LightGBM features plus the LLM's answer as a feature, counts persona) to lower Brier by 0.0002 to 0.0006 against 1544, short of the 0.001 bar.
On all 2,223 test people Brier was 0.0827, -0.0000 [-0.0002, +0.0002] against 1544: no change, so the hypothesis failed.
The LLM answer is again the feature with the largest gain in the trees, yet the stack is no better than with Haiku, and it is worse than Opus stacked (0723, 0.0823) and than Opus calibrated alone (0722, 0.0820); accuracy -0.0003 [-0.0012, +0.0006].
It used only 0711's cached answers with no key: 0 USD new spend (the cost in result.json is the cached answers' original price).
