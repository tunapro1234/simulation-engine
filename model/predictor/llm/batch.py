"""Message Batches path of the llm predictor (data["batch"]): the uncached prompts are asked through the Batches API at half
the list price, in chunks (the first small, as a price probe). Each good answer is written to the same cache file, in the
same format, as the normal path writes (the full request and response in "tries", plus the batch id), priced at the batch
rate and logged to the LEDGER ("llm predictor (batch)"); a failed one goes to <sha>.broken.json and the normal path asks it
again. usd_limit: stop (RuntimeError) before a chunk whose expected cost, at the mean cost per call so far, would take this
process's batch spend past it. Every batch is recorded in PENDING (id and custom_id -> prompt) as soon as it is created
and its id printed; a later run first collects any recorded batch by id (paid already: never resubmitted), then asks only
what is still missing. Input: the API client, prompts, categories, model, repeat, effort. Output: none (the cache files)."""
import json, os, time
from model.predictor.llm.predict import CACHE, cache_file, charge, parse, request_of, text_of

BATCH_PRICE = 0.5  # Message Batches: half the list price for input and output
CHUNKS = (50, 500)  # first chunk (a price probe), then the rest in chunks of this size
SPENT = {"usd": 0.0, "calls": 0}  # batch spend of this process, for usd_limit
PENDING = CACHE.parent / "api-batches"  # <batch id>.json while a batch's results are not yet in the cache


def collect(api, job_id, ids, categories, model, effort="low") -> None:
    """Waits for a batch and writes its answers to the cache (failures to .broken.json); then drops its PENDING record."""
    while api.messages.batches.retrieve(job_id).processing_status != "ended":
        time.sleep(30)
    for item in api.messages.batches.results(job_id):
        prompt, file = ids[item.custom_id], CACHE / (item.custom_id + ".json")
        cost, tries = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0}, []
        try:
            if item.result.type != "succeeded":
                tries.append({"request": request_of(prompt, model, effort), "error": item.result.type, "batch": job_id})
                raise ValueError(item.result.type)
            r = item.result.message
            tries.append({"request": request_of(prompt, model, effort), "response": r.to_dict(mode="json"), "batch": job_id})
            SPENT["usd"] += charge(r, model, cost, BATCH_PRICE, "llm predictor (batch)")
            SPENT["calls"] += 1
            file.write_text(json.dumps({"answer": parse(text_of(r), categories), "cost": cost, "tries": tries}))
        except (ValueError, KeyError, TypeError):
            broken = file.with_name(file.stem + ".broken.json")
            old = json.loads(broken.read_text())["tries"] if broken.exists() else []
            broken.write_text(json.dumps({"answer": None, "cost": cost, "tries": old + tries}))
    (PENDING / f"{job_id}.json").unlink(missing_ok=True)


def alive(pid) -> bool:
    """True when process pid still runs (its batch is not an orphan: that run collects it itself)."""
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, TypeError):
        return False
    except PermissionError:
        return True
    return True


def ask(api, prompts, categories, model, repeat, usd_limit=None, effort="low") -> None:
    """Asks the uncached prompts through the Message Batches API, in chunks; each good answer is written to its cache file
    exactly as probabilities() would (with the batch id in its try), failures to <sha>.broken.json. Stops (RuntimeError)
    before a chunk whose expected cost would take SPENT past usd_limit."""
    CACHE.mkdir(exist_ok=True)
    PENDING.mkdir(exist_ok=True)
    for record in sorted(PENDING.glob("*.json")):  # a batch from a run that died while waiting: already paid, collect it
        saved = json.loads(record.read_text())
        if saved["model"] == model and saved.get("effort", "low") == effort and not alive(saved.get("pid")):
            print(f"llm predictor: collecting earlier batch {saved['id']}", flush=True)  # with its own run's categories
            collect(api, saved["id"], saved["ids"], saved.get("categories", categories), model, effort)
    todo = [p for p in prompts if not cache_file(p, model, repeat, effort).exists()]
    while todo:
        size = CHUNKS[1] if SPENT["calls"] else CHUNKS[0]
        chunk, todo = todo[:size], todo[size:]
        if usd_limit is not None and SPENT["calls"] and SPENT["usd"] + SPENT["usd"] / SPENT["calls"] * len(chunk) > usd_limit:
            raise RuntimeError(f"llm predictor: batch spend {SPENT['usd']:.2f} USD, the next {len(chunk)} calls would pass {usd_limit} USD")
        ids = {cache_file(p, model, repeat, effort).stem: p for p in chunk}
        job = api.messages.batches.create(requests=[{"custom_id": i, "params": request_of(p, model, effort)} for i, p in ids.items()])
        (PENDING / f"{job.id}.json").write_text(json.dumps({"id": job.id, "model": model, "effort": effort, "ids": ids,
                                                         "pid": os.getpid(), "categories": list(categories)}))
        print(f"llm predictor: batch {job.id}, {len(chunk)} prompts", flush=True)
        collect(api, job.id, ids, categories, model, effort)
