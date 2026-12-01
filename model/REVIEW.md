# model/ review log

date | reviewer | approved/rejected | note
---|---|---|---
2026-12-01 | omega-main (Fable) | approved, with two fixes | Read 7c8f8ab (12 files, ~500 lines). Little bloat. To fix: (1) the demographic persona and the LLM prompt both write the heading "About this customer:", so it appears twice in the prompt; the heading should be in one place. (2) Real data loads in 6 s, so `sahte.py` (fake data) is no longer needed; delete it if nothing uses it. Kept on purpose: four of the five constraints in the world model are assumptions and cannot be tested with this data; they stay because Tuna wants to see the constraints, off by default in experiments.
