We expected the fixed LightGBM to give exactly its full-test predictions on the 500 test people of the Haiku and Sonnet nodes, since a person's prediction no longer depends on the sample.
It did: the paired difference is 0 on every metric; Brier on these people is 0.0816 with a top-10% hit rate of 0.458 (base 0.114).
The hypothesis held. This is the LightGBM number the 500-people LLM nodes are compared with (best LLM: calibrated Sonnet, 0.0870, top-10% 0.393).
