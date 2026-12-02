"""PASTA-like attention steering: the persona text (write_persona) goes in the prompt of a frozen base model
(Qwen3-1.7B-Base), and in layers LAYERS every attention score towards a persona token gets +log(alpha), so the model
"looks at" the persona more; alpha = 1 is exactly the plain prompt. The raw P(yes) = sigmoid(logit(" Yes") - logit(" No")) is
then calibrated as in numbers_as_text_calibrated (slope and intercept fitted on open people at a fake cutoff).
Input: data (people, history, categories, cutoff, period_days; target is never read), write_persona(person row, that person's history, data).
Output: grid for test people only (everyone if there is no split), columns person, category, probability;
attrs["cost"] and attrs["calibration"] {a, b, n_fit, fake_cutoff, alpha}.
ALPHA = 2 had the best ranking in an open-people trial (AUC 0.669 / 0.678 / 0.671 at 1 / 2 / 4, within noise); LAYERS is a guess."""
import math
import time
import numpy as np
import pandas as pd
import torch
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.masking_utils import eager_mask
from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward
from model.predictor.calibration import fit, logit
from model.predictor.lightgbm.predict import bought_in
from model.predictor.numbers_as_text.predict import MODEL, load_model, machine_cost, question, yes_probability

ALPHA = 2.0            # attention boost towards persona tokens
LAYERS = range(8, 20)  # which of the 28 layers are steered


def attention(module, query, key, value, attention_mask, persona_mark=None, **kw):
    """Eager attention; in steered layers adds persona_mark (B, K: log(alpha) on persona tokens, 0 elsewhere) to the scores."""
    if persona_mark is not None and module.layer_idx in LAYERS:
        attention_mask = attention_mask + persona_mark[:, None, None, -key.shape[2]:].to(attention_mask.dtype)
    return eager_attention_forward(module, query, key, value, attention_mask, **kw)


AttentionInterface.register("attention_steering", attention)
AttentionMaskInterface.register("attention_steering", eager_mask)


def prompt_ids(tok, data, write_persona, people, cutoff, alpha):
    """Token ids for every person × category (person-major), the persona written from purchases before cutoff, and the marks."""
    history = data["history"][data["history"]["date"] < cutoff]
    rows, groups = data["people"].set_index("person", drop=False), dict(tuple(history.groupby("person")))
    head = tok.encode("About this customer:\n")
    questions = [tok.encode("\n\n" + question(c, cutoff, data["period_days"])) for c in data["categories"]]
    ids, marks = [], []
    for person in people:
        p = tok.encode(write_persona(rows.loc[person], groups.get(person, history.iloc[:0]), data).strip() or "Nothing is known.")
        ids += [head + p + q for q in questions]
        marks += [[0.0] * len(head) + [math.log(alpha)] * len(p) + [0.0] * len(q) for q in questions]
    return ids, marks


def predict(data, write_persona, alpha=ALPHA) -> pd.DataFrame:
    p, categories, cutoff = data["people"], list(data["categories"]), data["cutoff"]
    train = list(p.loc[p["split"] == "open", "person"]) if "split" in p else list(p["person"])
    people = list(p.loc[p["split"] == "test", "person"]) if "split" in p else list(p["person"])
    fake = cutoff - pd.Timedelta(days=data["period_days"])
    name, start = data.get("model") or MODEL, time.time()
    model, tok, yesno = load_model(name, attention="attention_steering")
    z_train = logit(yes_probability(model, yesno, *prompt_ids(tok, data, write_persona, train, fake, alpha)))
    a, b = fit(z_train, bought_in(data["history"], train, categories, fake, cutoff).to_numpy(float))
    z = logit(yes_probability(model, yesno, *prompt_ids(tok, data, write_persona, people, cutoff, alpha)))
    del model
    torch.cuda.empty_cache()
    print(f"attention_steering: alpha = {alpha}, a = {a:.3f}, b = {b:.3f}")
    grid = pd.MultiIndex.from_product([people, categories], names=["person", "category"])
    predictions = grid.to_frame(index=False).assign(probability=1 / (1 + np.exp(-(a * z + b))))
    predictions.attrs["cost"] = machine_cost(name, start)
    predictions.attrs["calibration"] = {"a": float(a), "b": float(b), "n_fit": len(train), "fake_cutoff": f"{fake:%Y-%m-%d}",
                                        "alpha": alpha}
    return predictions
