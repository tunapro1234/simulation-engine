We expected the LLM feature from Opus 5.5 instead of Haiku in 1544's stacking (LightGBM features plus the LLM's answer as a feature, counts persona) to lower Brier by 0.0003 to 0.0008 against 1544, short of the 0.001 bar.
On all 2,223 test people Brier went from 0.0828 to 0.0823, -0.0005 [-0.0007, -0.0003] against 1544: a real gain in our expected range, under the bar, so the hypothesis failed.
Stacking with Opus (0.0823) is worse than Opus calibrated alone (0722, 0.0820): LightGBM's features add nothing once the LLM is strong, and the stack overfits a little.
Accuracy moved -0.0007 [-0.0015, +0.0002].
It used only 0722's cached answers with no key: 0 USD new spend (the cost in result.json is the cached answers' original price).
