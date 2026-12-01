With an empty persona every person gets the same prompt, so this experiment is one shared answer for everyone: the LLM's own guess of the 20 category base rates.
We expected it to lose to the measured shared rate, because in the pilot the LLM guessed far too high; it did: the mean guess was 0.26 against a true 0.11 (HOME 0.55, HEALTH_PERSONAL_CARE 0.48).
On the same 500 test people Brier rose from 0.101 to 0.132 (paired difference +0.031, interval +0.027 to +0.035), so the hypothesis held.
Across the 5 repeats (5 calls, 0.0015 USD) Brier moved between 0.125 and 0.138 (sd 0.005), so one shared answer is noisy.
Next: give the LLM something about the person (demographics, purchase history) and see whether it beats this node.
