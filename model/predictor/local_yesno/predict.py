"""Local yes/no reader: a frozen base language model (default Qwen3-1.7B-Base, on the GPU) reads the persona (write_persona) and
each category's question; the answer is P(yes) = sigmoid(logit(" Yes") - logit(" No")) at the answer position, uncalibrated.
The same prompt as persona_text_calibrated / attention_steering with alpha = 1: "About this customer:\n" + persona + "\n\n" +
question. The persona is run once per person and its key/value cache is shared by the person's 20 questions (about 10x
faster for long personas); the yes - no logit is read in float32.
llm_calibrated uses this instead of the API when data["model"] is a local base model (its LOCAL), so a node can change only the model.
Input: data (people, history, categories, cutoff, period_days; target is never read), write_persona.
Output: columns person, category, probability for data["people"] (test people only if there is a split); attrs cost (model, gpu, gpu_seconds, usd), fallback_people
(0), calls ({}: nothing is cached)."""
import time
import pandas as pd
import torch
from model.predictor.numbers_as_text.predict import MODEL, load_model, machine_cost, question

HEAD = "About this customer:\n"


def write_prompt(persona, categories, cutoff, days) -> str:
    """The text for the site's Prompts tab: the first category's prompt (every category is asked the same way)."""
    return (HEAD + (persona.strip() or "Nothing is known.") + "\n\n" + question(categories[0], cutoff, days)
            + f"\n[the same question is asked for each of the {len(categories)} categories; P(yes) is read from the next token]")


def person_yes(model, tok, yesno, persona_ids, question_ids) -> list:
    """P(yes) for one persona and every question: the persona runs once, its cache is repeated for the questions, which are
    right-padded (padding sits after each question's last token, so causal attention never sees it). The yes - no logit is
    computed in float32 from the last hidden state (bf16 logits are coarse: steps of about 0.06 in P near 0.5)."""
    with torch.no_grad():
        cache = model.model(input_ids=torch.tensor([persona_ids], device="cuda"), use_cache=True).past_key_values
        n, L = len(question_ids), max(map(len, question_ids))
        cache.batch_repeat_interleave(n)
        q = torch.tensor([x + [0] * (L - len(x)) for x in question_ids], device="cuda")
        mask = torch.tensor([[1] * (len(persona_ids) + len(x)) + [0] * (L - len(x)) for x in question_ids], device="cuda")
        h = model.model(input_ids=q, attention_mask=mask, past_key_values=cache).last_hidden_state
        h = h[torch.arange(n, device="cuda"), torch.tensor([len(x) - 1 for x in question_ids], device="cuda")].float()
        w = model.lm_head.weight
        return torch.sigmoid(h @ (w[yesno[0]] - w[yesno[1]]).float()).cpu().tolist()


def predict(data, write_persona) -> pd.DataFrame:
    name, start = data.get("model") or MODEL, time.time()
    people, categories, cutoff = data["people"], list(data["categories"]), data["cutoff"]
    if "split" in people:  # as the API predictor: test people only (the fit call passes open people without split)
        people = people[people["split"] == "test"]
    model, tok, yesno = load_model(name)
    history = data["history"][data["history"]["date"] < cutoff]
    groups = dict(tuple(history.groupby("person")))
    questions = [tok.encode("\n\n" + question(c, cutoff, data["period_days"])) for c in categories]
    rows = []
    for _, person in people.iterrows():
        text = write_persona(person, groups.get(person["person"], history.iloc[:0]), data).strip() or "Nothing is known."
        rows += zip([person["person"]] * len(categories), categories,
                    person_yes(model, tok, yesno, tok.encode(HEAD + text), questions))
    del model
    torch.cuda.empty_cache()
    out = pd.DataFrame(rows, columns=["person", "category", "probability"])
    out.attrs.update(cost=machine_cost(name, start), fallback_people=0, calls={})
    return out
