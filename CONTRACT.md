# simulation-engine: shared contract (v2, 2 Dec 2026)

The common rules for omega-data, omega-model and omega-verification. Only omega-main edits this file; if you want a change, message omega-main. This replaces `SOZLESME.md`.

## Goal

Build the **simplest working system** that simulates US e-commerce customers on real data, then grow it one experiment at a time. Tuna follows every experiment on https://sim.tunapro.xyz/.

## Language (Tuna, 1 Dec)

Code and conversations are in **English**: file and folder names, identifiers, column names, comments, docstrings, commit messages, docs, site text, bp messages.

## Gall's law (Tuna's firm rule)

1. **The simplest end-to-end line first.** One part changes at a time.
2. **As little code as possible.** Plain Python. No frameworks, class hierarchies, config systems, abstraction layers or "might need it later" code. One file does one job and stays around 100 lines.
3. **A human can read it.** Each file starts with 2-3 sentences: what it does, what goes in, what comes out. Tuna reads the code on the site.
4. **Each method in its own folder.** A new method is a new folder; methods do not edit each other.
5. **Python only.** One shared environment: `/srv/omega/sim/.venv` (GPU work: `.venv-gpu`).
6. **Bloat review is required.** When a folder is done, its owner messages omega-main: "review: <folder>, <commit>". omega-main (Fable) reads it and writes one line to that folder's `REVIEW.md`. Unreviewed code does not enter `stable`.
7. **Git.** Branches: `old` (everything before 1 Dec 2026, read-only copy at `/srv/omega/sim-old`), `dev` (everyone works here, small commits, only your own folders), `stable` (reviewed; only omega-main merges). **Push (Tuna, 3 Dec): the repo is public** at github.com/tunapro1234/simulation-engine with exactly these three branches, `stable` the default. Only omega-main pushes: `stable` after each merge, `dev` with it. Everything committed is therefore public within hours: before every commit check there is no key, no raw row of a `publish_rows = False` dataset and nothing private in it. No `git checkout` (one shared working tree). No data files, personal information, keys or guesses about Talp in the repo.

## Folders and owners

```
/srv/omega/sim/
  run.py                      runs one experiment from its plan       (omega-verification)
  data/<dataset>/             one folder per dataset                   (omega-data)
  data/datasets.json          the dataset list shown on the site       (omega-data)
  model/persona/<method>/     ways to write a persona                  (omega-model)
  model/predictor/<method>/   what makes the prediction                (omega-model)
  model/world/                world model: business constraints        (omega-model)
  model/methods.json          the method list shown on the site        (omega-model)
  verification/               scoring and statistics                   (omega-verification)
  experiments/<date>-<name>/  one folder per experiment                (plan: whoever runs it; result: run.py)
  site/                       generator for sim.tunapro.xyz           (omega-verification)
```

## Interfaces (plain functions)

| File | Function | Notes |
|---|---|---|
| `data/<dataset>/load.py` | `load(cutoff=None) -> dict` | keys: `people` (one row per person, with `split` = `open` or `test`), `history` (purchases before the cutoff), `target` (after the cutoff: person, category, bought 0/1), `target_orders` (after the cutoff: person, date, category; one order = one person on one day, counted per category when the category matters), `events` (dated real events), `categories`, `cutoff`, `period_days` |
| `model/persona/<method>/persona.py` | `write(person, history) -> str` | the `empty` method returns "" |
| `model/predictor/<method>/predict.py` | `predict(data, write_persona) -> DataFrame` | columns: person, category, probability. Never reads `target` or `target_orders` |
| `model/world/world.py` | `apply(demand, constraints, data=None) -> DataFrame` | applies business constraints to demand; `model/world/season.py` `weekly(data, people, constraints)` gives the weekly order forecast |
| `verification/score.py` | `score(prediction, target, baseline=None) -> dict` | numbers and chart data |

Run settings ride along in `data`: `run.py` sets `data["repeat"]` (0, 1, 2...) and `data["model"]` (from `setup.model`) before calling a predictor. A predictor that costs money or can fall back returns `predictions.attrs["cost"]` and `predictions.attrs["fallback_people"]`; `run.py` copies both into `result.json` and refuses a run whose reported model differs from `setup.model`. In `result.json`, `cost.usd` is API-equivalent (every answer at the price it first cost, cached ones included) and must never be summed as spend; `cost.usd_new` is what the run newly spent (from the ledger; `null` when unknown). An experiment id's HHMM is never reused.

Honesty rules: prediction and world code never see `target` or `target_orders` (`run.py` removes both before calling them). Training, tuning and prompt trials use `open` people only; experiment scores come from `test` people only. Cutoff 2022-07-01, target period 84 days. Trial runs never go through `run.py`.

Raw rows off the repo and site (3 Dec): a loader whose licence does not allow republishing rows returns `data["publish_rows"] = False` (rees46 does). `run.py` then writes `example_person` without `last_purchases` and saves `prompts.json` under DETAILS on depo1 instead of the experiment folder; the site shows only derived numbers for that dataset. Default (key absent) is today's behaviour.

## Experiments (Tuna, 2 Dec): no experiment stands alone

An experiment is a **question asked of a parent experiment**: take an existing experiment, change something, say in advance what you expect, run, and record whether you were right.

**Step 1. Plan, before running.** Create `experiments/YYYY-MM-DD-HHMM-<name>/plan.json` and commit it *before* the run:

```json
{
  "parent": "2026-12-02-0010-constant",
  "question": "Does purchase history predict the next 12 weeks better than one shared rate?",
  "reasoning": "People re-buy the same categories; the constant cannot tell people apart. 2-3 sentences.",
  "hypothesis": {"text": "Brier drops by at least 0.010 against the parent on the same people.",
                 "metric": "brier", "direction": "lower", "min_change": 0.010},
  "setup": {"data": "open-ecommerce", "cutoff": "2022-07-01", "sample": "test-all",
            "persona": "empty", "predictor": "lightgbm", "model": null,
            "constraints": {}, "repeats": 5, "weights": null}
}
```

- The **root** experiment (constant prediction) has `"parent": null` and no hypothesis.
- **Planes (Tuna, 3 Dec; proposed cut, not agreed until Tuna says so).** An objective is a plane: its own tree, its own data, its own ground truth, its own metric, its own base system as the first node after the constant. A method is not a tree: it attaches to a plane's base and is tried on every plane where the data allows (`methods.json` holds the list; a plan names the method it attaches). Planes: `persona` shown as **Sales** (who buys what; Amazon, LightGBM base), `retention` (how much of a video a person watches; KuaiRand/KuaiRec; base = video length only), `insight` (is a claim the LLM makes about a person true of what they do next; KuaiRec; base = the same claim scored on a swapped person), `sharing` (pilot only: shares are rare), `world` (store demand). Listed and closed: offers, version A or B, brand choice. Before the first paid run in a plane: a memorization probe, an ID-renaming check and a fresh test split or later cutoff with its own line in `verification/LOOKS.json`. Memory is a split inside each plane (short vs long history), not a plane. No run starts in a new plane before Tuna agrees to the cut; plans may be written.
- **Trees (Tuna, 2 Dec).** Every experiment sits in one tree. `persona` (Persona injection): how to put a person into a model; scored per person (Brier, top-10%); LightGBM sits here as the bar to beat. `world` (World model): what happens around the people's decisions (`model/world/`: budget, prices, stock, couriers, returns, events); scored on totals the data really has (weekly orders, category shares, real price changes, events such as Prime Day), never on assumed numbers alone. A plan may set `"tree"`; without it an experiment is in its parent's tree, so only the first node of a branch needs it, and all experiments before this rule are `persona`. The constant root belongs to every tree. A parent from another tree is allowed (a world experiment may start from LightGBM). **World trials never look at the scored window:** open and test people live in the same world, so open people's real totals after the cutoff give the answer away. Choose world variants on a fake cutoff in an earlier year that has the same event inside its window (e.g. 2019-07-01 for Prime Day, 2021-07-01 for the summer season).
- **Change one variable** of `setup` against the parent whenever possible. The changed variables are not written by hand: `run.py` and the site compute them as the difference between the two `setup` blocks.
- `weights` is how people are counted when scoring: `null` (everyone equal) or `"population"` (raked to US adults, `data/weights`). Each experiment is scored with its own plan's weights.
- `sample` and `repeats` are variables too. State them deliberately: is the sample large enough to see `min_change`, and is the method random enough to need repeats? `verification/` provides the number to check against (smallest difference we can detect at a given sample size, measured from earlier experiments). LLM predictors need a measured run-to-run noise before single runs are trusted.

**Step 2. Run.** `python run.py experiments/<name>` reads the plan and writes `result.json`:

- metrics with confidence intervals, on `test` people;
- the paired difference against the parent **on the same people**, with a confidence interval;
- every repeat's numbers, and their spread (run-to-run noise is reported apart from sampling uncertainty);
- `cost`: model id, number of calls, input and output tokens, US dollars (API-equivalent for `claude -p`; machine cost for GPU or AWS runs), wall-clock seconds;
- `verdict`: `held`, `failed` or `inconclusive`, computed by rule from the hypothesis and the paired interval, never by hand;
- the git commit, and for LLM runs a few example prompts and answers.

**Step 3. Abstract.** Whoever ran it writes `ABSTRACT.md` (3-5 plain sentences): what we expected and why, what happened, whether the hypothesis held, what this suggests next.

Failed and inconclusive experiments stay; they are results. The experiments recorded before this version are re-run under this protocol as the first nodes of the tree (constant as root, then LightGBM, then the LLM arms); the old records are removed from the tree (git history keeps them).

## Search loop (Tuna, 3 Dec): the engine that moves by itself

A search is many cheap trials chosen and judged without a person in the loop. It lives in `search/` (owner omega-talp).
- **Trials use open people only**, at a fake cutoff one period before the real one. A trial never touches test people or the scored window. Trials need no plan.json; each is one line in `search/trials.jsonl` (variant, its code or prompt, score, cost, who proposed it), so nothing is hidden.
- **Score of a trial**: paired against the current best on the same open people. Ranking is the open gap, so the search maximises ranking (per-category AUC, DSC) with Brier beside it, calibrator cross-fitted.
- **Loop**: propose N variants (an LLM reads the trial log and writes them) -> run them in parallel (Haiku, Batches API) -> keep the best few -> propose again. It stops on a budget or when a generation brings no gain.
- **Only a confirmation is an experiment**: the search's winner gets one plan.json (parent, hypothesis, bar by the PLAN.md rule, expectation) and is scored once on test people. Its page links the trial log and says how many variants were tried.
- Until 13:00 on 3 Dec omega-talp runs this without asking; reviews happen after the fact.

## Layer notes

- **Data (omega-data):** datasets used by the most cited human-simulation papers first. Default: Open E-Commerce 1.0. `data/datasets.json` is a flat list: name, one-line description, paper title and link, size, licence, whether it is on disk, advantages, disadvantages. Links are opened and checked, never written from memory.
- **Model (omega-model):** persona methods (including the ones Tuna used in beebench and edsl), predictors (constant, LightGBM/XGBoost, LLM, base-model methods on open weights). `model/methods.json` is a flat list in the same shape as the dataset list: name, kind (persona or predictor), one-line idea, paper title and link, advantages, disadvantages, code folder.
- **World model (omega-model):** the deterministic part outside the persona's decision. `model/world/graph.json` describes it as a graph for the site: nodes (persona decision, demand, price floor, budget, stock and warehouse capacity, courier capacity, returns, company cash, fulfilled orders, revenue...) and edges (what affects what); each node marked `implemented` or `planned`, and `from data` or `assumption`.
- **Verification (omega-verification):** the simplest statistics that answer the hypothesis: Brier, accuracy, category share error, intervals, paired comparison with the parent, detectable difference, verdict rule. Plus `run.py`, experiment records and the site.

## Site (omega-site from 3 Dec; built by omega-verification before): https://sim.tunapro.xyz/

Root `/srv/omega/sim/site/cikti` (path fixed by the web server). Static HTML. **No password anywhere on the site** (Tuna, 2 Dec). JavaScript only for search, the code browser, the ask box, the tree canvas, the experiment list (filter, sort, column toggle) and opening the side list at the current experiment. `site-yap` style: white, one accent, lots of space, **pictures over text**, at most two sentences per paragraph. Check every page with `site-kontrol` (desktop and mobile screenshots) before reporting. Publishing must never leave the site half built: build into a new folder and swap it in (Tuna hit a 404 during a rebuild). No guesses about Talp.

- **Main header:** Home · Experiments · Methods · Data · World, and a **search box** that filters experiments by any text (name, method, changed variable, hypothesis, verdict, abstract). No Difficulties page (the notes stay in the repo as `NOTES.md`).
- **Home:** the hero is the **experiment tree**: one node per experiment, the edge labelled with the changed variable, the node coloured by verdict and carrying its main number. **Top left of the tree, a switch between trees** (Tuna, 2 Dec): plain links, one static page per tree, Persona injection first; each tree has one sentence saying its question and how it is scored; a parent from another tree shows as a grey node; an empty tree says so and links to the World page. **The tree is a canvas you move around in** (Tuna, 2 Dec), like a block-coding editor: drag to pan, wheel or pinch to zoom, small + / − / fit buttons, faint dot grid behind it, starts fitted to the whole tree, nodes stay links. One small plain-JS file that changes the SVG viewBox, no library; inside the canvas touch moves the tree, outside it the page scrolls; without JS the static tree still shows. Below: short sections (latest experiments, methods, data, world) that link onward.
- **Experiments:** the Experiments menu opens a **list page** (Tuna, 2 Dec): one static table, every experiment a row, its features as columns (tree, parent, persona, predictor, model, sample, verdict, main numbers, cost, time), with filters and sorting in one small plain-JS file; without JS the table still shows. On experiment pages the list sits on the far left, grouped by date, and **scrolls inside itself**. Each experiment page has its own header: name, link to parent, changed variables as `from → to`, hypothesis with verdict badge, one row of facts (model, compute, cost, people, repeats, time), and a **Download** button. Tabs: Abstract · Results · Pipeline · Code.
  - Results are charts with one "how to read" sentence each: one person walked through, top-10% hit rate against base rate, this experiment against its parent and the constant, per-category predicted against actual, calibration, repeats spread.
  - **Download (Tuna, 2 Dec, important):** one button per experiment gives everything about it as JSON so other people can analyse it: plan, result, abstract, commit, the code files it used, every prediction with the real outcome, calibration numbers, and (LLM runs) every API request and response. Large parts (calls) may be a second file next to it. `experiments.json` lists all experiments with their download links.
  - **Pipeline tab (Tuna, 2 Dec):** how this experiment gets from the data to the prediction, step by step, mostly pictures: the people and their history (distributions), the persona text that is written from them (one real example, length distribution), the final prompt, the model call, the answers (distribution of predicted probabilities against the real rate), and the calibration step when there is one (the two numbers, before and after). It replaces the Prompts tab.
  - Code tab (Tuna, 2 Dec): a **small file browser**, not vim. It shows **only this experiment's part**: its own folder (plan, result, abstract) and the files it used at that commit, not the whole repo; folders open on click. Right: the clicked file with line numbers and syntax colours. Built as static files at publish time; nothing runs on the server. The files this experiment used are marked.
- **Methods, Data:** flat lists built from `methods.json` and `datasets.json`: name, one line, paper link, advantages, disadvantages, where it is used. No paragraphs.
- **World:** a drawn graph from `graph.json` (solid = implemented, dashed = planned; colour = from data or assumption). Almost no text.
- **Ask per experiment (Tuna, 3 Dec; owner omega-site):** every experiment page has the ask box too; a question there is answered from that experiment (plan, result, abstract, prompts, gap, its parent chain) by the same `ask/` service. Same limits as the Home box.
- **Ask box (Tuna, 2 Dec; owner omega-site from 3 Dec, folder `ask/`):** under the experiment tree on Home, anyone can ask about the experiments ("how do we do X", "is this really good") and Sonnet answers. One small Python service (`ask/server.py`, standard library + `anthropic`), bound to 127.0.0.1, run by systemd as user omega, reached at `/ask/` through nginx; no login (no password anywhere). Model `claude-sonnet-5-5`, effort medium, no tools. Its only knowledge is one cached system prompt built from the repo: every experiment's plan, main result numbers, verdict and abstract, methods.json, datasets.json, the experiment rules of this file, and the code of the personas, predictors, run.py and verification; rebuilt when a new result.json appears. It answers only from that material, says so when the material does not cover a question, is plainly critical (compares with the constant and LightGBM, gives intervals, names the experiment), never guesses about Talp or any company, answers in the language of the question. Limits so a public box cannot drain the budget: **a daily spend cap** for the box (counted from its own ledger lines), 20 questions per hour per visitor, 1,000 characters per question, last 6 turns of the conversation. Every call follows the API rules above (full request and response kept, ledger line with `who: talp-ask`); the question log on depo1 keeps a hash of the visitor's IP, never the IP.

## Working rules

- The three agents run Opus high. Subagents: always `model: "opus"`, effort `high`; never Fable.
- **Server load (server-main, 2 Dec):** the server has 4 cores, and most of the load is the start-up of each `claude -p` (a Node process). **One `claude -p` at a time across all of omega on this server** (2 at once still kept tasks waiting for CPU a third of the time), started with `nice -n 19`. LLM batches run **between 23:00 and 03:00**; never 03:00-05:00 (backup window). No `site-kontrol` while a batch runs, and never a batch alongside a heavy install or training job. Whoever starts a batch tells the others first. Check `uptime` before a batch; if the 1-minute load is above 8, wait. Fewer, longer calls beat many short ones. Long CPU-heavy jobs that need no Claude login go to an AWS spot machine (`aws-spot ac compute-cad "<job, duration>"`, close it after).
- **Disk:** the SSD is at 88%. Model weights and datasets go under `/mnt/depo1/omega/sim/` (`HF_HOME=/mnt/depo1/omega/sim/hf`), never into `/root/.cache`.
- **Experiment details live on the HDD (Tuna, 2 Dec).** Git keeps only the small readable files of an experiment: `plan.json`, `result.json`, `ABSTRACT.md`, `prompts.json`. Everything bulky goes to `/mnt/depo1/omega/sim/`: `experiments/<name>/` (predictions.parquet, calls.json.gz, the download files), `llm-cache/api/` (every API call in full) and `llm-cache/cli/` (old `claude -p` answers). Code names these places with absolute path constants, like `LEDGER` and `HF` already do; no symlinks inside the repo. The site serves downloads from the HDD folder (one link in the build folder), so a publish does not rewrite them.
- **LLM access (Tuna, 2 Dec): the Anthropic API**, model `claude-haiku-5-5` by default. Use an LLM through the API for everything except base-model and activation-steering work (those need open weights). API calls do not load this server, so the one-at-a-time and night rules above apply only to `claude -p`, which is no longer used for experiments. The key is omega's own: `/etc/omega/anthropic_api_key` (root:omega 640, readable only from omega-model's box, so LLM experiments are run by omega-model; path in env `OMEGA_ANTHROPIC_KEY_FILE`); read it from the file, never print, log, copy or commit it. **Budget: a monthly cap set by Tuna; the figure is not written in this repo (ask omega-main).** **Keep every API call in full (Tuna, 2 Dec):** the request body (model, system, messages, parameters) and the whole response (text, stop reason, usage, id), failed tries included; never headers or the key. Record real cost (tokens x list price) in every result, and append every paid call outside `run.py` (trials) to `/mnt/depo1/omega/sim/api-cost.jsonl` so the month's total can be summed. Anything above 20 USD in one run: one line to omega-main first.
- GPU: the local RTX 3060 is shared; check `nvidia-smi` before a run, free the memory after, no persistent LLM service. For base-model work that does not fit (for example a Gemma base model), Tuna allows an AWS spot machine: ask omega-main, who arranges it with server-main. Record its cost in the experiment.
- Data over 1 GB goes under `/mnt/depo1/omega/sim/` (slow, not backed up; never delete or overwrite raw data). Downloaded files are untrusted: keep them in their own folder and read them with `python -I`.
- `/srv/omega/tuna-mesajlari/` is private; do not read it. Ports and subdomains: ask omega-main.
- File ownership: nothing to do (default ACLs on `/srv/omega` handle it; no `chown`, no `chmod`). The agents are moving from root to the Linux user `omega`, each in its own box (server-main, 2 Dec): data, model and verification can write all of `/srv/omega/sim` and `/mnt/depo1/omega/sim`, everything else is read-only, `/tmp` is private per box. Keep nothing you need in a scratchpad; put it in the repo or `NOTES.md`.
- No AskUserQuestion. Do not wait for Tuna; apply a sensible default and say so.
- Keep a short `NOTES.md` per layer for what was tried and why it did not work.
- Reports: `bp msg omega-main "..."`, short plain English, at meaningful steps.
