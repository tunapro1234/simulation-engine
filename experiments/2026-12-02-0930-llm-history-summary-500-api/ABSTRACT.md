We expected Haiku through the Anthropic API to score like the same prompts through `claude -p`, at most 0.005 Brier worse, since only the access path changed.
It did: Brier 0.0922 against 0.0921, a paired difference of +0.0001 [-0.0015, +0.0017] on the same 500 test people, with no fallbacks.
The hypothesis held; the API run cost 0.22 USD and took 3.5 minutes at 8 parallel calls.
Next: the LLM persona arms on all 2,223 test people through the API.
