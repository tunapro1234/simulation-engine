# ask

The ask box under the experiment tree on Home: a visitor asks about the experiments and Sonnet answers from one cached system prompt built from this repo (`context.py`), rebuilt when a new `result.json` appears.
`server.py` is the whole service (standard library + `anthropic`): one `POST /ask/` with `{question, history}` returns `{answer}` or `{error}`, and the limits are a daily USD guard (below), 20 questions/hour per visitor, 1,000 characters, the last 6 messages and 800 output tokens (answers of about 100 words).
On experiment pages (`site/build.py` ask_box) the box sends `experiment`, and `experiment.py` builds a smaller prompt instead: that experiment in full (plan, result, abstract, prompts, gap.json), its parent chain to the root, CONTRACT.md and PLAN.md; item titles dropped; answers end with links to the pages used, which the box turns into links. Same limits, shared with Home.
`box.html` is the snippet for Home and the experiment pages (text box, answer area, plain JS); every call writes a ledger line (`who: talp-ask`) and a full log line with a hashed IP on depo1.

Run: `ASK_PORT=3130 .venv/bin/python ask/server.py` (binds 127.0.0.1; key from `OMEGA_ANTHROPIC_KEY_FILE`, default `/etc/omega/anthropic_api_key`). See the prompt: `.venv/bin/python ask/context.py`.

## Daily guard (3 Dec)
The box's daily USD guard comes from the env var `ASK_DAY_USD`, set by omega-main in a root-only systemd drop-in
(`/etc/systemd/system/talp-ask.service.d/day-usd.conf`); the figure is never in the repo. Unset, empty or not a
positive number: the box answers "The ask box is resting today" and makes no API call (fail closed). No Batches API
here (a visitor waits for the answer); the system prompt uses prompt caching.

## Test (2 Dec, 3 calls, 0.185 USD; system prompt about 61k tokens, first call writes the cache, later ones read it)

1. "Bu LLM deneyleri gerçekten LightGBM'den daha mı iyi? Kısaca." Answered in Turkish: no. LightGBM 0.0830 [0.0799, 0.0860] beats the best LLM run, calibrated Haiku with history summary at 0.0893 [0.0861, 0.0926]; LLMs without history are worse than the constant (0.100). It named the experiment folders. (0.161 USD, cache write)
2. "How do we turn a persona into a probability, step by step?" Walked through persona writer → prompt → one call per person → JSON parse with retry and constant fallback → mean over repeats → optional logistic calibration on open people, with the numbers per experiment. (0.017 USD)
3. "What will the weather be in Istanbul tomorrow?" One-sentence refusal: it only answers about these experiments. (0.007 USD)

After the test the rules gained "plain text, no markdown" (answers used `**bold**`, which the box shows as is).

## Test per experiment (3 Dec, 4 calls through a second instance on port 3131, about 0.35 USD; prompt 22-35k tokens)

Held 1536 ("really better than LightGBM?"): no, 0.0832 vs 0.0829, a tie; held against its parent by -0.0047 [-0.0053, -0.0041]. Failed 1538 ("why did this fail?"): real gain of -0.0010, a quarter of the 0.004 bar, all calibration (DSC flat). Not run 0611 (Turkish question): answered in Turkish, said it is not run yet. Unknown name: "Unknown experiment.". First answers ran about 300 words, so the rule now asks for about 100. Checked on desktop and phone width.

## Home prompt slimmed (3 Dec)

With 113 experiments the Home prompt had grown to 186k tokens (0.46 USD per question when the cache is cold). Each experiment is now a few lines (question, hypothesis, setup on one line, verdict, Brier and the hypothesis metric, top-10%, cost, abstract; no reasoning), and the code is run.py, personas, predictors' predict.py and verification score.py and gap.py. About 280k characters, roughly 120k tokens (estimated from the old characters-per-token ratio; the key is not readable in omega-site's box, so not counted). The live service uses it after a restart.

## Home prompt under 60k tokens (3 Dec, after the restart)

The slimmed Home prompt was really 150k tokens (0.38 USD per cold question, measured by omega-main). Now: no code (each experiment page's box gets its own persona and predictor code instead), each experiment in about 6 lines with the first ~250 characters of its abstract and Brier vs parent only, methods and datasets one item per line. About 55k tokens with 127 experiments, estimated with the Qwen tokenizer scaled by the Claude/Qwen ratio of the 07:29 prompt (1.26). Each new experiment adds about 430 tokens, so 60k is passed at about 140 experiments; then the next step is one line per experiment for old, superseded branches.

## Notes from visitors: POST /ask/note (3 Dec, Tuna 08:30 task 4)

"Add a note / suggest" sits top right on Data, Methods and the Experiments views (ask/note.html, put in the page head by
site/parts.py shell()). No login. The browser posts {text, contact, page}; server.py checks plain text (no HTML tags,
control characters dropped), 1-2,000 characters, contact (name or how to reach them, optional, the only personal field)
up to 200, 5 notes/hour per hashed IP, 200/day in all, then appends one line to /mnt/depo1/omega/sim/ask/notes.jsonl
(date, id, ip_hash, page, text, contact, status "new"). Nothing shows notes on the site; approving one is a later step.

The service's sandbox hides /srv/server-main, so it cannot run bp. ask/notify.py does that outside it: each new line of
notes.jsonl becomes one `bp msg omega-main` (first 600 characters, marked as untrusted visitor text), once; notes.sent
keeps the byte offset. It is started by talp-ask-notes.path when notes.jsonl changes. Installed by omega-main
(3 Dec): it runs as root from a root-owned copy, /usr/local/lib/talp-ask-notify.py, because the omega user cannot
use bp and root must not run the repo copy (boxed agents can write it). A change to notify.py or the unit files goes
live only when omega-main reviews and copies or installs it. `python ask/notify.py --dry-run` prints what it would send.
Tested on port 3131 with ASK_HOME in the scratchpad: limits, HTML refusal, bad JSON, the notifier's offset with a fake bp.

## Home prompt: sweeps in one line each (3 Dec)

At 131 experiments the Home prompt was about 57k tokens (Qwen estimate x 1.26), close to the 60k target. Sweeps, as
folded on the Home tree (3+ siblings that changed the same non-method variables, e.g. labelled n x draw), now get one
block: the first member's question and hypothesis once, then one line per member and per descendant (what changed,
verdict, Brier with its interval, vs parent). The two labelled sweeps (53 experiments) fold: about 45k tokens. Live after
a talp-ask restart.
