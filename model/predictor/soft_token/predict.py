"""Soft-token predictor: the person's recent purchase counts become ONE learned virtual token in front of the question
"will this customer buy in category X?" asked to a frozen base model (Qwen3-1.7B-Base); P(yes) = sigmoid(logit(" Yes") - logit(" No")).
u = log1p(counts in the 20 categories + total, last WINDOW days); a Linear(21 -> d_model) turns u into the
token, starting as the embedding of " customer" for everyone (zero weights; an all-zero token gives NaN gradients).
Only the projector is trained, with BCE on history labels (fake cutoff = cutoff - period_days, label = bought in the
next period_days days), on `open` people only; then every person is predicted at the real cutoff.
Input: data (people, history, categories, cutoff, period_days; target is never read), write_persona (unused).
swap=True (used by soft_token_swap) gives each person another person's u at prediction time (fixed derangement, seed 0).
Output: person × category grid, columns person, category, probability."""
import time
import numpy as np
import pandas as pd
import torch
from model.predictor.lightgbm.predict import bought_in
from model.predictor.numbers_as_text.predict import MODEL, counts, load_model, machine_cost, question

EPOCHS = 2     # epochs over (open person, category) pairs
LR = 1e-3      # Adam learning rate
BATCH = 64     # people per step (one category per step, so no padding is needed)
BRIDGE = "\nThe token above summarises an Amazon customer's recent purchases.\n"


def vector(data, people, cutoff) -> torch.Tensor:
    return torch.tensor(np.log1p(counts(data["history"], people, list(data["categories"]), cutoff).to_numpy(float)),
                        dtype=torch.float32, device="cuda")


def yes_logit(model, yesno, question_emb, proj, u):
    """question_emb: embeddings of one category's text (L, d). The virtual token goes first; returns logit(Yes) - logit(No)."""
    token = proj(u).to(torch.bfloat16)[:, None, :]
    x = torch.cat([token, question_emb.expand(len(u), -1, -1)], 1)
    lg = model(inputs_embeds=x, logits_to_keep=1).logits[:, -1].float()
    return lg[:, yesno[0]] - lg[:, yesno[1]]


def train_projector(model, yesno, embedded, U, Y, customer):
    """Trains the projector: U (n, 21) person vectors, Y (n, 20) 0/1 labels, embedded = list of 20 question embeddings."""
    torch.manual_seed(0)
    proj = torch.nn.Linear(U.shape[1], model.config.hidden_size).cuda()
    torch.nn.init.zeros_(proj.weight)
    proj.bias.data.copy_(customer)
    opt = torch.optim.Adam(proj.parameters(), lr=LR)
    steps = [(c, i) for c in range(Y.shape[1]) for i in range(0, len(U), BATCH)]
    for epoch in range(EPOCHS):
        total = 0.0
        for j in torch.randperm(len(steps)).tolist():
            c, i = steps[j]
            idx = torch.randperm(len(U), generator=torch.Generator().manual_seed(epoch * 1000 + c))[i:i + BATCH]
            z = yes_logit(model, yesno, embedded[c], proj, U[idx])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, Y[idx, c])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"soft_token: epoch {epoch + 1}/{EPOCHS}, mean BCE {total / len(steps):.4f}")
    return proj


def predict(data, write_persona=None, swap=False) -> pd.DataFrame:
    p = data["people"]
    people, categories = list(p["person"]), list(data["categories"])
    cutoff, days = data["cutoff"], data["period_days"]
    fake_cutoff = cutoff - pd.Timedelta(days=days)
    name, start = data.get("model") or MODEL, time.time()
    model, tok, yesno = load_model(name)
    embed = model.get_input_embeddings()
    embedded = [embed(torch.tensor(tok.encode(BRIDGE + question(c, cutoff, days)), device="cuda")) for c in categories]

    # 1) Training on open people: u at the fake cutoff, label = bought in the next period_days days.
    train_people = list(p.loc[p["split"] == "open", "person"]) if "split" in p else people
    y = bought_in(data["history"], train_people, categories, fake_cutoff, cutoff)
    Y = torch.tensor(y.to_numpy(float).reshape(len(train_people), len(categories)), dtype=torch.float32, device="cuda")
    customer = embed.weight[tok.encode(" customer")[0]].float()
    proj = train_projector(model, yesno, embedded, vector(data, train_people, fake_cutoff), Y, customer)

    # 2) Prediction for everyone at the real cutoff (swap: person i gets the u of person source[i]).
    U = vector(data, people, cutoff)
    if swap:
        order = np.random.default_rng(0).permutation(len(U))
        source = np.empty(len(U), dtype=int)
        source[order] = np.roll(order, -1)  # a cycle through a random order: nobody keeps their own u
        U = U[torch.as_tensor(source, device="cuda")]
    P = np.zeros((len(people), len(categories)))
    with torch.no_grad():
        for j, q in enumerate(embedded):
            for i in range(0, len(U), BATCH):
                P[i:i + BATCH, j] = torch.sigmoid(yes_logit(model, yesno, q, proj, U[i:i + BATCH])).cpu().numpy()
    del model
    torch.cuda.empty_cache()
    grid = pd.MultiIndex.from_product([people, categories], names=["person", "category"])
    predictions = grid.to_frame(index=False).assign(probability=P.ravel())
    predictions.attrs["cost"] = machine_cost(name, start)
    return predictions
