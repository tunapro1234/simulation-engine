"""PASTA-like attention steering (no training): the persona text (write_persona) goes in the prompt of a frozen base model
(Qwen3-1.7B-Base), and in layers LAYERS every attention score towards a persona token gets +log(ALPHA), so the model
"looks at" the persona more. ALPHA = 1 is exactly the plain prompt. Readout as in numbers_as_text: P(yes) = sigmoid(logit(" Yes") - logit(" No")).
Input: data (people, history, categories, cutoff, period_days; target is never read), write_persona(person row, that person's history).
Output: person × category grid, columns person, category, probability. ALPHA and LAYERS are first guesses, not yet tuned."""
import math
import time
import pandas as pd
import torch
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.masking_utils import eager_mask
from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward
from model.predictor.numbers_as_text.predict import MODEL, load_model, machine_cost, question, yes_probability

ALPHA = 2.0           # attention boost towards persona tokens
LAYERS = range(8, 20)  # which of the 28 layers are steered


def attention(module, query, key, value, attention_mask, persona_mark=None, **kw):
    """Eager attention; in steered layers adds log(ALPHA) to the scores of keys marked by persona_mark (B, K)."""
    if persona_mark is not None and module.layer_idx in LAYERS:
        attention_mask = attention_mask + math.log(ALPHA) * persona_mark[:, None, None, -key.shape[2]:].to(attention_mask.dtype)
    return eager_attention_forward(module, query, key, value, attention_mask, **kw)


AttentionInterface.register("attention_steering", attention)
AttentionMaskInterface.register("attention_steering", eager_mask)


def predict(data, write_persona) -> pd.DataFrame:
    people, history, categories = data["people"], data["history"], list(data["categories"])
    name, start = data.get("model") or MODEL, time.time()
    model, tok, yesno = load_model(name, attention="attention_steering")
    head = tok.encode("About this customer:\n")
    questions = [tok.encode("\n\n" + question(c, data["cutoff"], data["period_days"])) for c in categories]
    groups = dict(tuple(history.groupby("person")))
    ids, marks = [], []
    for _, s in people.iterrows():
        p = tok.encode(write_persona(s, groups.get(s["person"], history.iloc[:0])).strip() or "Nothing is known.")
        ids += [head + p + q for q in questions]
        marks += [[0] * len(head) + [1] * len(p) + [0] * len(q) for q in questions]
    probability = yes_probability(model, yesno, ids, marks)
    del model
    torch.cuda.empty_cache()
    grid = pd.MultiIndex.from_product([list(people["person"]), categories], names=["person", "category"])
    predictions = grid.to_frame(index=False).assign(probability=probability)
    predictions.attrs["cost"] = machine_cost(name, start)
    return predictions
