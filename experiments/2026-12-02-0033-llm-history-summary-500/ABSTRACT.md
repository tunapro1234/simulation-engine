We expected a short summary of each person's past purchases to help the LLM a lot, because past purchases are the strongest signal and in the open pilot Brier fell from 0.139 to 0.092.
On the same 500 test people Brier fell from 0.132 (LLM without persona) to 0.092 (paired difference -0.040, interval -0.043 to -0.037), so the hypothesis (at least 0.020 lower) held.
It also beats the shared rate (0.101 → 0.092), and its mean prediction (0.15, true 0.11) is far less inflated, but on these 500 people LightGBM still scores better (0.082).
500 calls cost 0.35 USD (API-equivalent) and took 14 minutes; one repeat only, so the next node measures run-to-run noise on the first 100 of these people.
Note: against its parent this node changed two things, persona and repeats (5 → 1), so the 5-run average had a small edge; 2026-12-02-0048-llm-history-summary-500-r1 re-pairs the same answers against a single-run parent.
