"""Smoke test before a GPU job's long run: loads the plan's model, takes the open person with the most purchases (the longest
persona), reads the 20 answers as local_yesno does and, for the lora_yesno predictor, runs one LoRA training step on that
persona (labels all 0: no label is read); for user_llm it checks that the untrained gates leave P(yes) unchanged, then runs
20 pretraining steps and one training step. Catches a bad environment or an out-of-memory before hours of machine time.
Input: python gpu/smoke.py experiments/<name>. Output: one line with persona tokens, seconds and peak GPU memory."""
import importlib, json, pathlib, sys, tempfile, time
import torch
from model.predictor.local_yesno.predict import HEAD, person_yes
from model.predictor.numbers_as_text.predict import load_model, question

setup = json.loads((pathlib.Path(sys.argv[1]) / "plan.json").read_text())["setup"]
data = importlib.import_module(f"data.{setup['data']}.load").load(setup["cutoff"])
data.pop("target"); data.pop("target_orders", None)
history = data["history"][data["history"]["date"] < data["cutoff"]]
people = data["people"][data["people"]["split"] == "open"].set_index("person")
top = history[history["person"].isin(people.index)]["person"].value_counts().index[0]
text = importlib.import_module(f"model.persona.{setup['persona']}.persona").write(people.loc[top], history[history["person"] == top], data)
model, tok, yesno = load_model(setup["model"])
persona = tok.encode(HEAD + text)
questions = [tok.encode("\n\n" + question(c, data["cutoff"], data["period_days"])) for c in data["categories"]]
start = time.time()
p = person_yes(model, tok, yesno, persona, questions)
line = f"smoke ok: {setup['model']}, {len(persona)} persona tokens, read {time.time() - start:.2f} s, P(yes) {p[0]:.3f}"
if setup["predictor"] == "lora_yesno":
    lora = importlib.import_module("model.predictor.lora_yesno.predict")
    start = time.time()
    lora.train(model, tok, yesno, [(persona, questions, [0.0] * len(questions))] * lora.ACCUMULATE, pathlib.Path(tempfile.mkdtemp()) / "smoke.pt")
    line += f", {lora.ACCUMULATE} training examples {time.time() - start:.1f} s"
if setup["predictor"] == "user_llm":  # gate 0 must read exactly as the frozen model; then 20 pretraining steps and one training step
    ul = importlib.import_module("model.predictor.user_llm.predict")
    start, events, user = time.time(), ul.Events(history, {c: i + 3 for i, c in enumerate(data["categories"])}), ul.UserLLM(model)
    user.set(*events.cut(top, data["cutoff"]))
    same = max(abs(a - b) for a, b in zip(p, person_yes(model, tok, yesno, persona, questions)))
    assert same < 1e-6, f"gate 0 changed P(yes) by {same}"
    ul.PRE_STEPS = 20
    ul.pretrain(user, events, list(people.index[:200]), data["cutoff"])
    ul.train(user, model, yesno, events, [(top, data["cutoff"], persona, questions, [0.0] * len(questions))] * ul.ACCUMULATE)
    user.set(*events.cut(top, data["cutoff"]))
    q = person_yes(model, tok, yesno, persona, questions)
    line += f", gate-0 identity ok, pretrain 20 steps + {ul.ACCUMULATE} training examples {time.time() - start:.1f} s, P(yes) after {q[0]:.3f}"
print(line + f", peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB of {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f}")
