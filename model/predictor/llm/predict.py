"""LLM predictor: asks Claude one question per person: "what is your probability of buying at least one item from each of these categories in the period_days days after the cutoff?".
Prompt = the write_persona(person row, that person's history) text (may be empty) + the question; the answer is a category -> probability JSON. Calls go through the `claude -p` CLI (subscription, no API key).
Input: data (reads people, history, categories, cutoff, period_days; never target), write_persona. Output: columns person, category, probability.
If people has a `split` column, only `test` people are asked: the LLM is not tuned, so asking open people would waste calls.
Broken/missing answer: asked once more; if it still fails, all of that person's categories get the constant prediction's value and the count is printed.
Cost: each cached answer keeps the CLI's own usage and USD from when it was asked; predictions.attrs["cost"] sums them (cached answers included,
so a re-run reports the true original cost) and counts how many came from the cache; attrs["fallback_people"] counts constant fallbacks.
data["model"] (default MODEL) and data["repeat"] (default 0) choose the model and enter the cache key."""
import hashlib, json, pathlib, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from model.predictor.constant.predict import predict as constant_predict

MODEL = "claude-haiku-5-5"  # default; data["model"] (set by run.py from the plan) overrides it
PARALLEL = 2  # this server has 4 cores and each `claude -p` start is a full Node process (server-main, 2 Dec)
CACHE = pathlib.Path(__file__).parent / "cache"  # the same prompt is never asked twice; must not enter the repo
SYSTEM = "You simulate a real US Amazon.com customer. Answer only with the JSON object requested, no other text."
FLAGS = ["--effort", "low", "--output-format", "json", "--tools", "", "--no-session-persistence", "--strict-mcp-config",
         "--setting-sources", "", "--settings", '{"language":"English"}', "--system-prompt", SYSTEM]


def write_prompt(persona, categories, cutoff, days) -> str:
    who = persona.strip() or "Nothing else is known about this customer."
    listing = "\n".join(f"- {c}" for c in categories)
    return (f"About this customer:\n{who}\n\n"
            f"For each product category below, give the probability (0 to 1) that this customer buys at least one "
            f"item in it on Amazon.com during the {days} days starting {cutoff:%B %d, %Y}.\n"
            f"Categories:\n{listing}\n\n"
            'Reply with one JSON object mapping each category name exactly as written to a number, e.g. {"name": 0.3}.')


def call(prompt, model, cost) -> str:
    """One `claude -p` call in an empty folder (so the project's CLAUDE.md is not loaded); adds the CLI's usage to `cost`."""
    with tempfile.TemporaryDirectory() as empty_dir:
        r = subprocess.run(["claude", "-p", "--model", model] + FLAGS, input=prompt, capture_output=True, text=True, cwd=empty_dir, timeout=300)
    envelope = json.loads(r.stdout)
    u = envelope.get("usage", {})
    cost["calls"] += 1
    cost["input_tokens"] += u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0)
    cost["output_tokens"] += u.get("output_tokens", 0)
    cost["usd"] += envelope.get("total_cost_usd") or 0
    if envelope.get("is_error"):
        raise ValueError(envelope.get("result"))
    return envelope["result"]


def parse(text, categories) -> dict:
    """Reads the JSON between the first { and the last } of the answer; every category must be there, values are clipped to [0, 1]."""
    d = json.loads(text[text.index("{"): text.rindex("}") + 1])
    return {c: min(1.0, max(0.0, float(d[c]))) for c in categories}


def probabilities(prompt, categories, model, repeat):
    """Disk cache first; otherwise at most two tries. Returns (answer or None, cost of asking it, came from cache)."""
    file = CACHE / (hashlib.sha256(f"{model}{SYSTEM}{prompt}#repeat{repeat}".encode()).hexdigest() + ".json")
    if file.exists():
        saved = json.loads(file.read_text())
        return saved["answer"], saved["cost"], True
    cost = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0}
    for _ in range(2):
        try:
            answer = parse(call(prompt, model, cost), categories)
        except (ValueError, KeyError, TypeError, subprocess.SubprocessError):
            continue
        CACHE.mkdir(exist_ok=True)
        file.write_text(json.dumps({"answer": answer, "cost": cost}))
        return answer, cost, False
    return None, cost, False


def predict(data, write_persona) -> pd.DataFrame:
    people, history, categories = data["people"], data["history"], list(data["categories"])
    if "split" in people:
        people = people[people["split"] == "test"]
    model = data.get("model") or MODEL
    groups = dict(tuple(history.groupby("person")))
    prompts = {s["person"]: write_prompt(write_persona(s, groups.get(s["person"], history.iloc[:0])), categories, data["cutoff"], data["period_days"])
               for _, s in people.iterrows()}
    unique = list(dict.fromkeys(prompts.values()))  # the same prompt (e.g. empty persona) is asked only once
    with ThreadPoolExecutor(PARALLEL) as pool:
        results = dict(zip(unique, pool.map(lambda i: probabilities(i, categories, model, data.get("repeat", 0)), unique)))
    answers = {prompt: r[0] for prompt, r in results.items()}
    cost = {"model": model, "cached_calls": sum(r[2] for r in results.values())}
    for key in ["calls", "input_tokens", "output_tokens", "usd"]:
        cost[key] = sum(r[1][key] for r in results.values())

    fallback = constant_predict(data)["probability"].iloc[0]
    rows, broken = [], 0
    for person, prompt in prompts.items():
        a = answers[prompt]
        broken += a is None
        rows += [(person, c, a[c] if a else fallback) for c in categories]
    if broken > len(prompts) / 10:  # a mass failure such as a used-up quota: do not silently fall back to the constant, stop (thanks to the cache a rerun resumes where it stopped)
        raise RuntimeError(f"llm predictor: answer unreadable for {broken}/{len(prompts)} people")
    if broken:
        print(f"llm predictor: answer unreadable for {broken}/{len(prompts)} people, used the constant prediction ({fallback:.3f})")
    predictions = pd.DataFrame(rows, columns=["person", "category", "probability"])
    predictions.attrs["cost"] = cost
    predictions.attrs["fallback_people"] = broken
    return predictions
