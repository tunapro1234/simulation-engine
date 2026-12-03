"""LLM predictor: asks Claude one question per person: "what is your probability of buying at least one item
from each of these categories in the period_days days after the cutoff?".
Prompt = the write_persona(person row, that person's history, data) text (may be empty) + the question; the answer is a
category -> probability JSON. Calls go to the Anthropic API (SDK, effort low unless data["effort"], setup "effort"); the key is read from the file named by
the env var OMEGA_ANTHROPIC_KEY_FILE (default KEY_FILE) and never printed. Until 2 Dec 2026 the prompts went through `claude -p`.
Input: data (reads people, history, categories, cutoff, period_days; never target), write_persona.
Output: columns person, category, probability.
If people has a `split` column, only `test` people are asked: the LLM is not tuned, so asking open people would waste calls.
Broken/missing answer: asked once more; if it still fails, all of that person's categories get the constant
prediction's value and the count is printed.
Cost: real tokens x list price, kept with each cached answer; attrs["cost"] sums them (cached answers included, so a
re-run reports the true original cost) and counts how many came from the cache; attrs["fallback_people"] counts constant
fallbacks; attrs["calls"] maps each person to the absolute path of the cache file (full request and response) that answered.
Every paid call is also appended to the omega-wide LEDGER. data["model"] and data["repeat"] enter the cache key, and so
does data["effort"] when it is not "low".
data["batch"] (setup "batch", default ON since 3 Dec; false only with setup "live_reason"): the uncached prompts go first
through the Message Batches API at half the list price (model/predictor/llm/batch.py); data["usd_limit"] (setup "usd_limit") stops it before it would pass that many USD."""
import datetime, hashlib, json, os, pathlib, sys, threading
from concurrent.futures import ThreadPoolExecutor
import anthropic
import pandas as pd
from model.predictor.constant.predict import predict as constant_predict

MODEL = "claude-haiku-5-5"  # default; data["model"] (set by run.py from the plan) overrides it
# USD per million input / output / cache-read tokens (claude-api skill, 2 Dec 2026; Haiku: prompts under 100K tokens);
# a cache write costs 1.25x input. Prompts here set no cache_control, so cache tokens should stay 0.
PRICE = {"claude-haiku-5-5": (0.10, 0.50, 0.01), "claude-sonnet-5-5": (2.00, 10.00, 0.10),
         "claude-opus-5-5": (4.00, 20.00, 0.20)}  # USD per million input, output, cache-read tokens (claude-api skill, cached 2026-11-03)
KEY_FILE = "/etc/omega/anthropic_api_key"  # omega's own key, readable by omega-model only
LEDGER = pathlib.Path("/mnt/depo1/omega/sim/api-cost.jsonl")  # one line per paid call, for the monthly total
PARALLEL = 8  # API calls do not load this server (CONTRACT, LLM access)
MAX_TOKENS = 8000  # thinking counts towards it; the JSON answer itself is ~300 tokens
# the same prompt is never asked twice; experiment details live on the HDD; ../cli holds the old `claude -p` answers
CACHE = pathlib.Path("/mnt/depo1/omega/sim/llm-cache/api")
SYSTEM = "You simulate a real US Amazon.com customer. Answer only with the JSON object requested, no other text."
STORE_SYSTEM = "You simulate a real customer of an online store. Answer only with the JSON object requested, no other text."


def system_of(prompt) -> str:  # a question about another store (data["store"], e.g. REES46) gets a system prompt without Amazon;
    return SYSTEM if "Amazon.com" in prompt else STORE_SYSTEM  # every Amazon prompt keeps SYSTEM, so its cache key is unchanged
TRANSIENT = (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError)  # after the SDK's retries
LOCK = threading.Lock()  # ledger lines from parallel calls must not interleave


def write_prompt(persona, categories, cutoff, days, store="Amazon.com") -> str:
    if persona.startswith("About this customer:\n"): return persona  # a whole prompt (model/persona/search_winner): used as written
    who = persona.strip() or "Nothing else is known about this customer."
    listing = "\n".join(f"- {c}" for c in categories)
    return (f"About this customer:\n{who}\n\n"
            f"For each product category below, give the probability (0 to 1) that this customer buys at least one "
            f"item in it on {store} during the {days} days starting {cutoff:%B %d, %Y}.\n"
            f"Categories:\n{listing}\n\n"
            'Reply with one JSON object mapping each category name exactly as written to a number, e.g. {"name": 0.3}.')


def client():
    """The API client; the key comes from the file named by OMEGA_ANTHROPIC_KEY_FILE (outside the repo), default KEY_FILE."""
    path = pathlib.Path(os.environ.get("OMEGA_ANTHROPIC_KEY_FILE", KEY_FILE))
    key = path.read_text().strip() if path.is_file() else ""
    if not key:
        raise RuntimeError(f"llm predictor: no Anthropic API key in {path} (set OMEGA_ANTHROPIC_KEY_FILE to the key file)")
    return anthropic.Anthropic(api_key=key, max_retries=5, timeout=120.0)


def request_of(prompt, model, effort="low") -> dict:
    return {"model": model, "max_tokens": MAX_TOKENS, "system": system_of(prompt), "output_config": {"effort": effort},
            "messages": [{"role": "user", "content": prompt}]}


def experiment_name() -> str:
    """The ledger's "experiment": the experiment folder run.py was started with, else the script's name."""
    for a in sys.argv[1:]:
        if pathlib.Path(a).parent.name == "experiments":
            return pathlib.Path(a).name
    return pathlib.Path(sys.argv[0]).stem or "python"


def charge(r, model, cost, rate=1.0, what="llm predictor", experiment=None) -> float:
    """Adds a response's tokens and USD (list price x rate) to `cost` and appends a LEDGER line; returns the USD.
    experiment: the ledger row's "experiment" (default: experiment_name())."""
    u, (usd_in, usd_out, usd_read) = r.usage, PRICE[model]
    read, write = u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0
    cost["calls"] += 1
    cost["input_tokens"] += u.input_tokens + read + write
    cost["output_tokens"] += u.output_tokens
    usd = rate * (u.input_tokens * usd_in + read * usd_read + write * 1.25 * usd_in + u.output_tokens * usd_out) / 1e6
    cost["usd"] += usd
    line = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "model": model, "input_tokens": u.input_tokens + read + write,
            "output_tokens": u.output_tokens, "usd": round(usd, 6), "who": "omega-model", "what": what,
            "experiment": experiment or experiment_name()}
    with LOCK, LEDGER.open("a") as f:
        f.write(json.dumps(line) + "\n")
    return usd


def text_of(r) -> str:
    if r.stop_reason != "end_turn":  # refusal or max_tokens: no usable answer
        raise ValueError(r.stop_reason)
    return "".join(b.text for b in r.content if b.type == "text")


def call(api, prompt, model, cost, tries, effort="low") -> str:
    """One API call; adds its tokens and list-price USD to `cost`, appends the full request and response (or the error)
    to `tries` (never headers or the key), returns the text of the answer."""
    request = request_of(prompt, model, effort)
    try:
        r = api.messages.create(**request)
    except TRANSIENT as e:
        tries.append({"request": request, "error": repr(e)})
        raise
    tries.append({"request": request, "response": r.to_dict(mode="json")})
    charge(r, model, cost)
    return text_of(r)


def parse(text, categories) -> dict:
    """Reads the JSON between the first { and the last } of the answer; every category must be there, values are clipped to [0, 1]."""
    d = json.loads(text[text.index("{"): text.rindex("}") + 1])
    return {c: min(1.0, max(0.0, float(d[c]))) for c in categories}


def cache_file(prompt, model, repeat, effort="low"):
    """Effort enters the key only when it is not "low", so every answer cached before setup "effort" keeps its file."""
    tag = "" if effort == "low" else f"#effort{effort}"
    return CACHE / (hashlib.sha256(f"{model}{system_of(prompt)}{prompt}#repeat{repeat}{tag}".encode()).hexdigest() + ".json")


def probabilities(api, prompt, categories, model, repeat, effort="low"):
    """Disk cache first; otherwise at most two tries, every try kept in full in the cache file ("tries"; entries made
    before 2 Dec 11:00 have none). A still-broken answer is not cached (a rerun asks again); its tries go to <sha>.broken.json.
    Returns (answer or None, cost of asking it, came from cache, the file that holds it)."""
    file = cache_file(prompt, model, repeat, effort)
    if file.exists():
        saved = json.loads(file.read_text())
        return saved["answer"], saved["cost"], True, file
    cost, tries = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0}, []
    CACHE.mkdir(exist_ok=True)
    for _ in range(2):
        try:
            answer = parse(call(api, prompt, model, cost, tries, effort), categories)
        except (ValueError, KeyError, TypeError) + TRANSIENT:
            continue
        file.write_text(json.dumps({"answer": answer, "cost": cost, "tries": tries}))
        return answer, cost, False, file
    broken = file.with_name(file.stem + ".broken.json")
    old = json.loads(broken.read_text())["tries"] if broken.exists() else []
    broken.write_text(json.dumps({"answer": None, "cost": cost, "tries": old + tries}))
    return None, cost, False, broken


def predict(data, write_persona) -> pd.DataFrame:
    people, history, categories = data["people"], data["history"], list(data["categories"])
    if "split" in people:
        people = people[people["split"] == "test"]
    model = data.get("model") or MODEL
    groups = dict(tuple(history.groupby("person")))
    persona = lambda s: write_persona(s, groups.get(s["person"], history.iloc[:0]), data)
    prompts = {s["person"]: write_prompt(persona(s), categories, data["cutoff"], data["period_days"],
                                       **({"store": data["store"]} if "store" in data else {})) for _, s in people.iterrows()}
    unique = list(dict.fromkeys(prompts.values()))  # the same prompt (e.g. empty persona) is asked only once
    repeat, effort = data.get("repeat", 0), data.get("effort") or "low"
    cached = {i: cache_file(i, model, repeat, effort).exists() for i in unique}  # before any batch writes new answers to the cache
    api = client() if not all(cached.values()) else None  # a fully cached re-run needs no key
    live = data.get("batch") is False  # Message Batches by default (omega-main, 3 Dec); live only with batch false and a reason
    if api and live and not data.get("live_reason"):
        raise ValueError("llm predictor: batch false (full-price live calls) needs setup live_reason")
    if api and not live:
        from model.predictor.llm.batch import ask  # what fails there is asked below the normal way
        ask(api, unique, categories, model, repeat, data.get("usd_limit"), effort)
    with ThreadPoolExecutor(PARALLEL) as pool:
        results = dict(zip(unique, pool.map(lambda i: probabilities(api, i, categories, model, repeat, effort), unique)))
    answers = {prompt: r[0] for prompt, r in results.items()}
    cost = {"model": model, "cached_calls": sum(cached.values())}  # cached before this run (a batch's new answers are not)
    for key in ["calls", "input_tokens", "output_tokens", "usd"]:
        cost[key] = sum(r[1][key] for r in results.values())

    fallback = constant_predict(data)["probability"].iloc[0]
    rows, broken = [], 0
    for person, prompt in prompts.items():
        a = answers[prompt]
        broken += a is None
        rows += [(person, c, a[c] if a else fallback) for c in categories]
    # a mass failure such as a used-up quota: do not silently fall back to the constant, stop (the cache lets a rerun resume)
    if broken > len(prompts) / 10:
        raise RuntimeError(f"llm predictor: answer unreadable for {broken}/{len(prompts)} people")
    if broken:
        print(f"llm predictor: answer unreadable for {broken}/{len(prompts)} people, used the constant prediction ({fallback:.3f})")
    predictions = pd.DataFrame(rows, columns=["person", "category", "probability"])
    predictions.attrs["cost"] = cost
    predictions.attrs["fallback_people"] = broken
    predictions.attrs["calls"] = {str(p): str(results[prompt][3]) for p, prompt in prompts.items()}  # absolute paths; str keys: REES46 person ids are numpy int64 (JSON)
    return predictions
