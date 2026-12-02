"""Numbers-as-text predictor (no training): a frozen base language model (Qwen3-1.7B-Base) reads the person's purchase
counts in the 20 categories over the last WINDOW days as plain text and answers "will this customer buy in category X?";
the probability is P(yes) = sigmoid(logit(" Yes") - logit(" No")) at the answer position. It is the text control for soft_token.
Input: data (people, history, categories, cutoff, period_days; target is never read), write_persona (unused).
Output: person × category grid, columns person, category, probability; attrs["cost"] = model, GPU, seconds, usd. Also holds the model loading, counts and yes/no readout
that soft_token and attention_steering import."""
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B-Base"  # default (pretrained only); data["model"] (set by run.py from the plan) overrides it
USD_PER_HOUR = {"NVIDIA L4": 0.86}  # AWS omega-gpu spot rate; the local RTX 3060 costs 0
HF = "/mnt/depo1/omega/sim/hf"   # weights live on the big disk, not the SSD
WINDOW = 365                     # days of history counted before the cutoff
BATCH = 64                       # sequences per GPU batch


def load_model(name=MODEL, attention="sdpa"):
    """Loads the frozen model on the GPU; returns model, tokenizer and the token ids of " Yes" and " No"."""
    tok = AutoTokenizer.from_pretrained(name, cache_dir=HF)
    model = AutoModelForCausalLM.from_pretrained(name, cache_dir=HF, dtype=torch.bfloat16, attn_implementation=attention)
    yes, no = tok.encode(" Yes"), tok.encode(" No")
    assert len(yes) == len(no) == 1, "Yes/No must be single tokens"
    return model.cuda().eval().requires_grad_(False), tok, (yes[0], no[0])


def machine_cost(name, start) -> dict:
    """predictions.attrs["cost"] of a GPU run: model id, GPU, seconds, usd = hours x machine rate."""
    seconds, gpu = time.time() - start, torch.cuda.get_device_name()
    return {"model": name, "gpu": gpu, "gpu_seconds": round(seconds, 1), "usd": round(seconds / 3600 * USD_PER_HOUR.get(gpu, 0.0), 4)}


def category_name(category) -> str:
    """ABIS_BOOK -> book, CELLULAR_PHONE_CASE -> cellular phone case."""
    return category.removeprefix("ABIS_").replace("_", " ").lower()


def question(category, cutoff, days) -> str:
    return (f"Question: Will this customer buy at least one item in the category \"{category_name(category)}\" on Amazon "
            f"in the {days} days starting {cutoff:%B} {cutoff.day}, {cutoff.year}?\nAnswer (Yes or No):")


def counts(history, people, categories, cutoff) -> pd.DataFrame:
    """Purchases per person in each category in the WINDOW days before the cutoff, plus 'total' over all categories."""
    h = history[(history["date"] < cutoff) & (history["date"] >= cutoff - pd.Timedelta(days=WINDOW))]
    s = h.groupby(["person", "category"]).size().unstack(fill_value=0).reindex(index=people, columns=categories, fill_value=0)
    s["total"] = h.groupby("person").size().reindex(people, fill_value=0)
    return s


def yes_probability(model, yesno, ids, persona_mark=None) -> np.ndarray:
    """P(yes) for each token-id list. Batches are left-padded (RoPE only sees relative positions, so padding is harmless).
    persona_mark (optional, a 0/1 list per token, e.g. "is persona") is padded the same way and passed on to the model as a
    keyword argument, where attention_steering's attention function picks it up."""
    out, extra = [], {}
    for i in range(0, len(ids), BATCH):
        chunk = ids[i:i + BATCH]
        L = max(map(len, chunk))
        input_ids = torch.tensor([[0] * (L - len(x)) + x for x in chunk], device="cuda")
        mask = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in chunk], device="cuda")
        if persona_mark is not None:
            extra["persona_mark"] = torch.tensor([[0] * (L - len(x)) + x for x in persona_mark[i:i + BATCH]], device="cuda")
        with torch.no_grad():
            lg = model(input_ids=input_ids, attention_mask=mask, logits_to_keep=1, **extra).logits[:, -1].float()
        out.append(torch.sigmoid(lg[:, yesno[0]] - lg[:, yesno[1]]).cpu().numpy())
    return np.concatenate(out)


def prompt_ids(tok, data, people, cutoff) -> list:
    """Token ids of the counts-as-text prompt for every person × category (person-major), asked at the given cutoff."""
    categories = list(data["categories"])
    s = counts(data["history"], people, categories, cutoff)
    questions = [tok.encode("\n\n" + question(c, cutoff, data["period_days"])) for c in categories]
    ids = []
    for person, r in s.iterrows():
        text = (f"An Amazon customer's purchases in the last {WINDOW} days: {r['total']} in total; "
                + ", ".join(f"{category_name(c)}: {r[c]}" for c in categories) + ".")
        prefix = tok.encode(text)
        ids += [prefix + q for q in questions]
    return ids


def predict(data, write_persona=None) -> pd.DataFrame:
    people, categories = list(data["people"]["person"]), list(data["categories"])
    name, start = data.get("model") or MODEL, time.time()
    model, tok, yesno = load_model(name)
    probability = yes_probability(model, yesno, prompt_ids(tok, data, people, data["cutoff"]))
    del model
    torch.cuda.empty_cache()
    grid = pd.MultiIndex.from_product([people, categories], names=["person", "category"])
    predictions = grid.to_frame(index=False).assign(probability=probability)
    predictions.attrs["cost"] = machine_cost(name, start)
    return predictions
