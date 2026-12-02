We expected a frozen base model (Qwen3-1.7B-Base) reading purchase counts as text to lose to the shared rate, because its raw yes/no answer is uncalibrated.
It did: the mean prediction was 0.32 against a true 0.11, and Brier rose from 0.100 to 0.140, so the hypothesis held.
It still ranks people somewhat (its top 10% bought 29% of the time against 11%), so the counts reach the model; the scale is wrong.
Next: the same counts as one trained virtual token, which also calibrates the answer.
