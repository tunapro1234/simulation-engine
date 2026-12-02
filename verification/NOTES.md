# Verification: difficulties

- 1 Dec: The pipeline could not be tested before real data existed. `model/sahte.py` (fake data, now deleted) was plugged in as a fake module and the run script (now `run.py`) ran in a temporary folder, so no real version number was used up.
- 1 Dec: The constant prediction stays below 0.5, so its accuracy equals saying "nobody buys". With rare purchases accuracy alone misleads; read it together with Brier and category share error.
- 1 Dec: Category share error is an absolute value, so it drifts upward under resampling; read its interval loosely.
- 1 Dec: The site overflowed sideways on mobile (a page with `margin: auto` inside a grid grew with its content). `site-kontrol` did not catch it on a `file://` address; only looking at the screenshot did.
- Open: the site shows code from the experiment's commit. A run made with uncommitted code shows code that is not what ran. Commit before running.
- 1 Dec night: The contract changed twice mid-work (version numbers became dated experiment names; one page became a tabbed site). The two old records moved from the versions folder to the experiments folder (now `experiments/`); the constant prediction was rerun with the open/test split and did not change (Brier 0.100).
- 1 Dec night: With tabs and five charts, the site generator (now `site/build.py`) grew to about 130 lines; HTML pieces moved to `site/parts.py`, the Markdown converter to `site/md.py` (our own small converter, to avoid a dependency).
- 1 Dec night: Bar charts scaled to the largest value made a lone 0.11 bar look full. Probability bars now use a 0 to 1 scale, other bars 0 to a bit above the largest value.
- 1 Dec night: Language switched to English mid-project. Site text, summaries and docstrings are translated; file, folder and function names stayed Turkish until the coordinated rename (2 Dec), when they became English too.

## 2 Dec: run.py v2
- `git status --porcelain` lines start with a space; `.strip()` on the whole output ate it on the first line, so the first changed file was misread. Use `.rstrip()`.
- The score is for the mean of the repeats' probabilities; averaging runs usually scores better than one run, so `repeat_mean` (mean of single-run scores) is kept next to it.

## 2 Dec: site work
- Before `site-kontrol` (Chromium), wait for a quiet server: no `claude -p` running (`pgrep -c -f '^claude -p --model'` is 0) and 1-minute load below 8 (`cut -d' ' -f1 /proc/loadavg`). Put the wait loop in a script file; `pgrep -f`/`pkill -f` with an unanchored pattern match the calling shell itself.
- The git index is shared by all omega agents: commit with explicit paths (`git commit <paths> -m ...`), never leave files staged.
- Code tab: vim behind a password was replaced by a static file browser (`site/browser.py`, `site/code.js`). An experiment's own folder is read from the newest commit, because its result and abstract are committed after the run.
- Screenshots live in /srv/omega/screens/ (outside the repo, so they are never committed).
- prompts.json was written only when the predictor module had its own `write_prompt`, so the llm_calibrated runs 1021, 1030 and 1031 had none. run.py now also uses llm's `write_prompt` for any predictor named `llm*` (bb7d95e). The three runs got theirs afterwards with no API calls: the prompt text depends only on the persona and prompt code, unchanged between their commits (0c2a462, b403d4b) and the rebuild, and the bars come from their saved predictions.parquet. Check: 1030's three prompts are identical to 0930's (same persona, same 500 people). For calibrated runs the bars are the calibrated probabilities, and the Prompts tab says so.

## 2 Dec: downloads and the half-built site
- Tuna got a 404 while build.py deleted and rewrote site/cikti. The build now goes to site/cikti-new and is swapped in
  with renameat2(RENAME_EXCHANGE), so the web server never sees a half or missing site. Unchanged code pieces and
  downloads are hard links to the live copies (experiments.json keeps each download's input key).
- API runs before 2 Dec 11:00 recorded neither which cache file answered whom nor the request. verification/backfill_calls.py
  re-ran their predictors from the cache with no key (no paid call possible), kept the index only where the rebuilt
  predictions equal predictions.parquet (all 12 did), and rebuilt each request, checked against the cache key's sha256.
  Calibrated runs got calibration.json the same way. calls.json.gz and requests.json.gz are gitignored like the cache.
  claude -p era runs have no call records in the download. The 500 calibration-fit answers of 1021/1030/1031 came the same
  way (fit_calls.json.gz, from 88ba4f4); their requests are not rebuilt (fake cutoff, open people).
- Pipeline tab (replaces Prompts): numbers in site/cikti/pipeline/<name>.json, recomputed only when the experiment's
  inputs change. Calibration a/b for 0830 and 0905 come from the run logs (3 decimals, omega-model). The claude -p era
  cache (model/predictor/llm/cache/) does not match prompts rebuilt with today's code (0 of 50 hits for 0031/0033/0049),
  so those runs have no call records.
- Bulky experiment files moved to the HDD (CONTRACT, Disk): run.DETAILS = /mnt/depo1/omega/sim/experiments/<name>/
  (predictions.parquet, calls/fit_calls/requests .json.gz, the download files + download-key.txt). run.detail() falls back
  to the git folder for runs whose files are not moved yet. A site/cikti/download -> DETAILS link gave 404
  (talp vhost has disable_symlinks on; www-data could not enter /mnt/depo1/omega). server-main added an nginx alias
  /download/ -> DETAILS instead (no listing), so the build has no link and copies nothing. Everything in DETAILS is
  public that way (predictions.parquet and call indexes too). download.SERVE_FROM_HDD = False would copy again.

- 2 Dec 11:40: the old runs' predictions.parquet, calls/fit_calls/requests.json.gz (57 files, 5 MB) moved from experiments/<name>/ to
  /mnt/depo1/omega/sim/experiments/<name>/ (copied, checked by sha256 and mtime, then the originals deleted). run.detail's
  fallback to the git folder now only matters for a run that was started before 6b99e45.
