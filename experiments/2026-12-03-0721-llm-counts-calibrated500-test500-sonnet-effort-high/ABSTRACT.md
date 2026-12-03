We expected Sonnet 5.5 at effort high instead of low, on 1553's setup (counts persona, calibrator fitted on 500 open people, 500 test people), to change Brier by 0 to -0.001, under the 0.0021 bar, because 1553 had moved Brier little and the calibrator removes level and spread.
Brier went from 0.0818 to 0.0820, +0.0001 [-0.0001, +0.0004] against 1553: no gain, so the hypothesis failed.
The answers barely changed: every call used about the same 326 output tokens as at effort low (largest 787 at high, none cut at max_tokens), so on this prompt Sonnet does almost no extra thinking at higher effort, and the fit was nearly the same (a 0.91 against 0.90, alpha 0.25).
Effort is not a lever for this task; model size is (Opus, 0710: -0.0018 against Haiku on the same people).
All 1,000 calls ran in three Message Batches: new spend 2.97 USD (ledger), far under the 18 USD limit set for longer thinking.
Record note (3 Dec, after the run): the plan changed two setup fields against 1553, not one: effort low -> high (the change tested) and usd_limit 5 -> 18. usd_limit only caps spend and was not reached, so it changed no answer; the verdict stays as recorded.
