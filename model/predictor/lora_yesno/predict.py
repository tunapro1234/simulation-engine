"""LoRA yes/no reader (GPU job B, Centaur style): local_yesno's frozen base model plus a LoRA adapter trained on OPEN people
at fake cutoffs, then read and calibrated exactly as llm_calibrated does for a local model (same prompt, P(yes) from the
yes - no logit, same calibrator). One training example = one open person at one fake cutoff: the persona as of that date, then
the 20 questions packed in one sequence (each question sees the persona and itself only, positions restart after the persona,
so it reads as local_yesno's shared cache does); loss = cross-entropy of P(yes) against "bought in the next period_days".
Honesty: fake cutoffs are fake - k x period_days (k = 1..CUTOFFS), fake = cutoff - period_days (the calibrator's cutoff), so every
label window ends by fake; only history before fake is read; target and test people are never used for training.
The adapter stays unmerged (merging into bf16 weights rounds the update away) and is saved to ADAPTERS, reused if present.
Input: data (people, history, categories, cutoff, period_days; target is never read), write_persona.
Output: test people (everyone if there is no split), columns person, category, probability; attrs cost (training included),
fallback_people 0, calls {}, calibration (the fitted numbers and the training summary)."""
import hashlib, math, pathlib, random, time
import numpy as np
import pandas as pd
import torch
from model.predictor.lightgbm.predict import bought_in
from model.predictor.llm_calibrated.predict import calibrator
from model.predictor.local_yesno.predict import HEAD, person_yes, write_prompt  # noqa: F401 (write_prompt: run.py's Prompts tab)
from model.predictor.numbers_as_text.predict import load_model, machine_cost, question

ADAPTERS = pathlib.Path("/mnt/depo1/omega/sim/lora")
CUTOFFS, RANK, ALPHA, LR, ACCUMULATE, MAX_HOURS = 2, 16, 32, 1e-4, 4, 3.5
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRA(torch.nn.Module):
    """y = W x + (ALPHA / RANK) B A x; A, B in float32 and trained, W frozen. B starts at 0, so training starts at the base model."""
    def __init__(self, base):
        super().__init__()
        self.base, self.scale = base, ALPHA / RANK
        self.A = torch.nn.Parameter(torch.randn(RANK, base.in_features, device="cuda") / math.sqrt(base.in_features))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, RANK, device="cuda"))

    def forward(self, x):
        return self.base(x) + (x @ self.A.T.to(x.dtype) @ self.B.T.to(x.dtype)) * self.scale


def packed(model, yesno, persona_ids, question_ids):
    """yes - no logit (float32) of every question from one sequence: the persona, then the questions side by side."""
    P, ids, pos, block, ends = len(persona_ids), list(persona_ids), list(range(len(persona_ids))), [0] * len(persona_ids), []
    for i, q in enumerate(question_ids):
        ids += q; pos += range(P, P + len(q)); block += [i + 1] * len(q); ends.append(len(ids) - 1)
    b = torch.tensor(block)
    allow = torch.ones(len(ids), len(ids), dtype=torch.bool).tril() & ((b[None, :] == 0) | (b[None, :] == b[:, None]))
    h = model.model(input_ids=torch.tensor([ids], device="cuda"), position_ids=torch.tensor([pos], device="cuda"),
                    attention_mask=allow[None, None].cuda(), use_cache=False).last_hidden_state[0, ends].float()
    return h @ (model.lm_head.weight[yesno[0]] - model.lm_head.weight[yesno[1]]).float()


def examples(data, write_persona, tok, people, fake):
    """(persona ids, question ids, labels) for each open person at each fake cutoff before `fake`, shuffled (seed 0)."""
    categories, days, history, out = list(data["categories"]), data["period_days"], data["history"], []
    for k in range(1, CUTOFFS + 1):
        c = fake - pd.Timedelta(days=days * k)
        before = history[history["date"] < c]
        groups = dict(tuple(before.groupby("person")))
        y = bought_in(history[history["date"] < fake], list(people["person"]), categories, c, c + pd.Timedelta(days=days))
        questions = [tok.encode("\n\n" + question(q, c, days)) for q in categories]
        for _, p in people.iterrows():
            text = write_persona(p, groups.get(p["person"], before.iloc[:0]), {**data, "cutoff": c}).strip() or "Nothing is known."
            out.append((tok.encode(HEAD + text), questions, [float(y[(p["person"], q)]) for q in categories]))
    random.Random(0).shuffle(out)
    return out


def train(model, tok, yesno, rows, path):
    """Adds LoRA to the target layers and trains it one epoch over rows (or loads it from path); returns a summary."""
    for module in list(model.modules()):
        for child, layer in list(module.named_children()):
            if child in TARGETS and isinstance(layer, torch.nn.Linear):
                setattr(module, child, LoRA(layer))
    params = {n: p for n, p in model.named_parameters() if n.endswith((".A", ".B"))}
    if path.exists():
        for n, v in torch.load(path).items():
            params[n].data.copy_(v)
        return {"adapter": str(path), "loaded": True}
    model.train(); model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer, start, losses, steps = torch.optim.AdamW(params.values(), lr=LR, weight_decay=0.0), time.time(), [], len(rows) // ACCUMULATE
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / steps))
    for i, (persona, qs, y) in enumerate(rows):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(packed(model, yesno, persona, qs), torch.tensor(y, device="cuda"))
        (loss / ACCUMULATE).backward(); losses.append(loss.item())
        if (i + 1) % ACCUMULATE == 0:
            optimizer.step(); schedule.step(); optimizer.zero_grad()
        if i % 200 == 0:
            print(f"lora_yesno: {i}/{len(rows)} loss {np.mean(losses[-200:]):.4f} {time.time() - start:.0f} s "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        if time.time() - start > MAX_HOURS * 3600:
            break
    model.gradient_checkpointing_disable(); model.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({n: p.detach().cpu() for n, p in params.items()}, path)
    return {"adapter": str(path), "loaded": False, "examples": len(rows), "used": i + 1, "train_seconds": round(time.time() - start),
            "loss_first_200": float(np.mean(losses[:200])), "loss_last_200": float(np.mean(losses[-200:]))}


def answers(model, tok, yesno, data, write_persona, people, cutoff) -> pd.Series:
    """P(yes) per (person, category) at `cutoff` from history before it, read as local_yesno does."""
    categories, history = list(data["categories"]), data["history"][data["history"]["date"] < cutoff]
    groups, questions, out = dict(tuple(history.groupby("person"))), [tok.encode("\n\n" + question(c, cutoff, data["period_days"])) for c in data["categories"]], {}
    with torch.no_grad():
        for _, p in people.iterrows():
            text = write_persona(p, groups.get(p["person"], history.iloc[:0]), {**data, "cutoff": cutoff}).strip() or "Nothing is known."
            out.update(zip([(p["person"], c) for c in categories], person_yes(model, tok, yesno, tok.encode(HEAD + text), questions)))
    return pd.Series(out, name="probability").rename_axis(["person", "category"])


def predict(data, write_persona) -> pd.DataFrame:
    name, start, people = data["model"], time.time(), data["people"]
    fake = data["cutoff"] - pd.Timedelta(days=data["period_days"])
    open_people = (people[people["split"] == "open"] if "split" in people else people).drop(columns="split", errors="ignore")
    test_people = people[people["split"] == "test"] if "split" in people else people
    model, tok, yesno = load_model(name)
    key = hashlib.sha256(f"{name} {fake:%Y-%m-%d} {CUTOFFS} {RANK} {ALPHA} {LR} {ACCUMULATE} {sorted(open_people['person'])}".encode()).hexdigest()[:16]
    summary = train(model, tok, yesno, examples(data, write_persona, tok, open_people, fake), ADAPTERS / f"{key}.pt")
    fit = answers(model, tok, yesno, {**data, "history": data["history"][data["history"]["date"] < fake]}, write_persona, open_people, fake)
    apply, info = calibrator(data.get("calibrator") or "percategory-own-rate", fit, data, list(open_people["person"]), fake)
    test = answers(model, tok, yesno, data, write_persona, test_people, data["cutoff"]).reset_index()
    out = test.assign(probability=np.clip(apply(test), 0, 1))
    del model
    torch.cuda.empty_cache()
    out.attrs.update(cost=machine_cost(name, start), fallback_people=0, calls={},
                     calibration={**info, "calibrator": data.get("calibrator"), "n_fit": len(open_people), "fake_cutoff": f"{fake:%Y-%m-%d}", "lora": summary})
    return out
