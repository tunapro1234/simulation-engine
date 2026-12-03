"""User-LLM reader (Ning et al. 2024, arXiv 2402.13598 v2), smallest version: local_yesno's frozen base model reads the same
persona and questions as 0700/0701, and also cross-attends to a small encoder's embeddings of the person's last EVENTS
purchases. Paper choices kept: an autoregressive (causal) event encoder, 6 layers, d 128, 8 heads, early fusion of
per-feature embeddings (§3.2, App. C); next-event pretraining with one cross-entropy per feature (§3.3); Flamingo-style
cross-attention gated by tanh(alpha), alpha starting at 0 (eq. 4), so the untrained model is exactly the frozen parent; LLM
frozen, encoder + cross-attention trained ("Enc", Table 3). Cross-attention sits after the top XLAYERS layers only (Fig. 4: the
upper layers use the encoder), so gradients and stored activations stay in those layers.
Event features (Amazon purchases): category (the VOCAB - 3 most frequent open-people categories + other), log price bucket,
quantity, log days since the previous purchase, log days until the as-of date.
Honesty: step 1 (pretraining) reads OPEN people's events before the earliest training cutoff only; step 2 trains on open
people at lora_yesno's fake cutoffs (fake - k x period_days, k = 1..CUTOFFS) with labels "bought in the next period_days",
so every label window ends by fake, the calibrator's cutoff; test people and target are never read. Encoder inputs at any
as-of date are the events strictly before it. Time caps: PRE_HOURS and MAX_HOURS.
Input: data (people, history, categories, cutoff, period_days), write_persona.
Output: test people x categories, columns person, category, probability; attrs cost (training included), fallback_people 0,
calls {}, calibration (the fitted numbers plus a training summary). Trained weights saved to ADAPTERS, reused if present; the raw
P(yes) (open people at fake, test people at cutoff) beside them as <weights>-raw.parquet."""
import hashlib, random, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from model.predictor.lightgbm.predict import bought_in
from model.predictor.llm_calibrated.predict import calibrator
from model.predictor.local_yesno.predict import HEAD, person_yes, write_prompt  # noqa: F401 (write_prompt: run.py's Prompts tab)
from model.predictor.lora_yesno.predict import ADAPTERS, CUTOFFS, packed
from model.predictor.numbers_as_text.predict import load_model, machine_cost, question

EVENTS, D, LAYERS, HEADS, VOCAB = 200, 128, 6, 8, 512  # encoder (paper: 6 layers, d 128, 8 heads)
XLAYERS, XHEADS, XDIM = 8, 8, 64  # cross-attention after the top 8 LLM layers
SIZES = (VOCAB, 14, 5, 12, 14)  # category, price, quantity, gap, until
WIDTHS = (64, 16, 8, 16, 24)  # per-feature embedding widths, concatenated (128) then projected to D
PRE_STEPS, PRE_BATCH, PRE_LR, PRE_HOURS = 3000, 64, 1e-3, 0.25
LR, WD, ACCUMULATE, MAX_HOURS = 1e-3, 0.1, 4, 2.0  # step 2 (paper Table 7: lr 1e-3, weight decay 0.1; cosine, 10% warmup)
EPOCH = pd.Timestamp("2000-01-01")


def bucket(x, n):
    return np.clip(np.floor(np.log2(np.asarray(x, float) + 1)), 0, n - 1).astype(np.int64)


class Events:
    """Each person's purchases as arrays sorted by date; cut(person, asof) gives the last EVENTS - 1 before asof after a start
    token, as (EVENTS, 5) ids, and a padding mask (True = padding)."""
    def __init__(self, history, vocab):
        h = history.sort_values(["person", "date"], kind="stable")
        self.day = (h["date"] - EPOCH).dt.days.to_numpy()
        gap = np.diff(self.day, prepend=-10**6)
        first = np.r_[True, h["person"].to_numpy()[1:] != h["person"].to_numpy()[:-1]]
        gap[first] = 10**6
        self.x = np.stack([h["category"].map(vocab).fillna(2).to_numpy(np.int64), bucket(h["price"].fillna(0).clip(lower=0), SIZES[1]),
                           np.clip(h["quantity"].fillna(1).to_numpy(), 0, SIZES[2] - 1).astype(np.int64), bucket(gap, SIZES[3]),
                           np.zeros(len(h), np.int64)], 1)
        self.rows = {p: (i[0], i[-1] + 1) for p, i in h.groupby("person", sort=False).indices.items()}

    def cut(self, person, asof):
        a, (lo, hi) = (asof - EPOCH).days, self.rows.get(person, (0, 0))
        end = lo + int(np.searchsorted(self.day[lo:hi], a))
        start = max(lo, end - (EVENTS - 1))
        x = np.zeros((EVENTS, 5), np.int64)
        x[0, 0] = 1  # start token
        n = end - start
        x[1:n + 1] = self.x[start:end]
        x[1:n + 1, 4] = bucket(a - self.day[start:end], SIZES[4])
        return x, np.arange(EVENTS) > n

    def last_days(self, person, before):
        """Event days of person strictly before `before` (pretraining as-of dates)."""
        lo, hi = self.rows.get(person, (0, 0))
        d = self.day[lo:hi]
        return d[d < (before - EPOCH).days]


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.ModuleList(nn.Embedding(s, w) for s, w in zip(SIZES, WIDTHS))
        self.fuse, self.pos = nn.Linear(sum(WIDTHS), D), nn.Embedding(EVENTS, D)
        layer = nn.TransformerEncoderLayer(D, HEADS, 4 * D, dropout=0.1, batch_first=True, norm_first=True)
        self.body, self.norm = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False), nn.LayerNorm(D)
        self.heads = nn.ModuleList(nn.Linear(D, SIZES[i]) for i in (0, 1, 3))  # next category, price, gap

    def forward(self, x, pad):
        h = self.fuse(torch.cat([e(x[..., i]) for i, e in enumerate(self.emb)], -1)) + self.pos.weight[: x.shape[1]]
        causal = torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device).triu(1)
        return self.norm(self.body(h, mask=causal, src_key_padding_mask=pad))


class Cross(nn.Module):
    """h + tanh(gate) x cross-attention(LayerNorm(h), event embeddings); computed in float32, gate starts at 0."""
    def __init__(self, width):
        super().__init__()
        self.norm, self.q = nn.LayerNorm(width), nn.Linear(width, XHEADS * XDIM, bias=False)
        self.kv, self.o = nn.Linear(D, 2 * XHEADS * XDIM, bias=False), nn.Linear(XHEADS * XDIM, width, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, h, memory, pad):
        B, T = h.shape[:2]
        memory, pad = memory.expand(B, -1, -1), pad.expand(B, -1)  # the question pass repeats one person's cache
        q = self.q(self.norm(h.float())).view(B, T, XHEADS, XDIM).transpose(1, 2)
        k, v = self.kv(memory).view(B, -1, 2, XHEADS, XDIM).permute(2, 0, 3, 1, 4)
        a = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=~pad[:, None, None, :])
        return h + (torch.tanh(self.gate) * self.o(a.transpose(1, 2).reshape(B, T, -1))).to(h.dtype)


class UserLLM(nn.Module):
    """Encoder + cross-attention blocks hooked onto the top XLAYERS layers of a frozen model; set(x, pad) before each read."""
    def __init__(self, model):
        super().__init__()
        self.encoder, layers = Encoder(), model.model.layers
        self.cross = nn.ModuleList(Cross(model.config.hidden_size) for _ in range(XLAYERS))
        self.memory = None
        for block, layer in zip(self.cross, layers[len(layers) - XLAYERS:]):
            layer.register_forward_hook(self.hook(block))
        self.cuda()

    def hook(self, block):
        def run(module, args, output):
            if self.memory is None:
                return output
            h = output[0] if isinstance(output, tuple) else output
            h = block(h, *self.memory)
            return (h, *output[1:]) if isinstance(output, tuple) else h
        return run

    def set(self, x, pad):
        x, pad = torch.as_tensor(x, device="cuda")[None], torch.as_tensor(pad, device="cuda")[None]
        self.memory = (self.encoder(x, pad), pad)


def pretrain(user, events, people, end):
    """Step 1: next-event prediction (category, price, gap; mean of the three cross-entropies) on open people's events before
    `end`, as-of dates drawn among each person's own event days."""
    days = {p: events.last_days(p, end) for p in people}
    days = {p: d for p, d in days.items() if len(d) > 1}
    names, rng, enc = list(days), np.random.default_rng(0), user.encoder
    opt = torch.optim.AdamW(enc.parameters(), lr=PRE_LR, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (PRE_STEPS // 10)) * 0.5 * (1 + np.cos(np.pi * min(s, PRE_STEPS) / PRE_STEPS)))
    enc.train(); start, losses = time.time(), []
    for step in range(PRE_STEPS):
        batch = [events.cut(p, EPOCH + pd.Timedelta(days=int(rng.choice(np.r_[days[p][1:], (end - EPOCH).days]))))
                 for p in rng.choice(names, PRE_BATCH)]
        x = torch.as_tensor(np.stack([b[0] for b in batch]), device="cuda")
        pad = torch.as_tensor(np.stack([b[1] for b in batch]), device="cuda")
        h, keep = enc(x, pad)[:, :-1], ~pad[:, 1:]
        loss = sum(nn.functional.cross_entropy(head(h)[keep], x[:, 1:, i][keep]) for head, i in zip(enc.heads, (0, 1, 3))) / 3
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); losses.append(loss.item())
        if step % 500 == 0:
            print(f"user_llm pretrain: {step}/{PRE_STEPS} loss {np.mean(losses[-500:]):.3f} {time.time() - start:.0f} s", flush=True)
        if time.time() - start > PRE_HOURS * 3600:
            break
    return {"pretrain_steps": step + 1, "pretrain_seconds": round(time.time() - start), "pretrain_loss_first_100": float(np.mean(losses[:100])),
            "pretrain_loss_last_100": float(np.mean(losses[-100:])), "pretrain_people": len(names)}


def examples(data, write_persona, tok, people, fake):
    """(person, cutoff, persona ids, question ids, labels) per open person at each of lora_yesno's fake cutoffs, shuffled (seed 0)."""
    categories, days, history, out = list(data["categories"]), data["period_days"], data["history"], []
    for k in range(1, CUTOFFS + 1):
        c = fake - pd.Timedelta(days=days * k)
        before = history[history["date"] < c]
        groups = dict(tuple(before.groupby("person")))
        y = bought_in(history[history["date"] < fake], list(people["person"]), categories, c, c + pd.Timedelta(days=days))
        questions = [tok.encode("\n\n" + question(q, c, days)) for q in categories]
        for _, p in people.iterrows():
            text = write_persona(p, groups.get(p["person"], before.iloc[:0]), {**data, "cutoff": c}).strip() or "Nothing is known."
            out.append((p["person"], c, tok.encode(HEAD + text), questions, [float(y[(p["person"], q)]) for q in categories]))
    random.Random(0).shuffle(out)
    return out


def train(user, model, yesno, events, rows):
    """Step 2: encoder + cross-attention on the yes/no loss through the frozen model, one epoch over rows (lora_yesno's packing)."""
    params = list(user.parameters())
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    steps = max(1, len(rows) // ACCUMULATE)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, steps // 10)) * 0.5 * (1 + np.cos(np.pi * min(s, steps) / steps)))
    user.train(); start, losses = time.time(), []
    for i, (person, c, persona, qs, y) in enumerate(rows):
        user.set(*events.cut(person, c))
        loss = nn.functional.binary_cross_entropy_with_logits(packed(model, yesno, persona, qs), torch.tensor(y, device="cuda"))
        (loss / ACCUMULATE).backward(); losses.append(loss.item())
        if (i + 1) % ACCUMULATE == 0:
            opt.step(); sched.step(); opt.zero_grad()
        if i % 200 == 0:
            gates = [round(torch.tanh(b.gate).item(), 3) for b in user.cross]
            print(f"user_llm: {i}/{len(rows)} loss {np.mean(losses[-200:]):.4f} gates {gates} {time.time() - start:.0f} s "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        if time.time() - start > MAX_HOURS * 3600:
            break
    user.eval(); user.memory = None
    return {"examples": len(rows), "used": i + 1, "train_seconds": round(time.time() - start), "loss_first_200": float(np.mean(losses[:200])),
            "loss_last_200": float(np.mean(losses[-200:])), "gates": [torch.tanh(b.gate).item() for b in user.cross]}


def answers(user, model, tok, yesno, events, data, write_persona, people, cutoff) -> pd.Series:
    """P(yes) per (person, category) at `cutoff` from history before it, read as local_yesno does, with the person's events."""
    categories, history = list(data["categories"]), data["history"][data["history"]["date"] < cutoff]
    groups, out = dict(tuple(history.groupby("person"))), {}
    questions = [tok.encode("\n\n" + question(c, cutoff, data["period_days"])) for c in categories]
    with torch.no_grad():
        for _, p in people.iterrows():
            text = write_persona(p, groups.get(p["person"], history.iloc[:0]), {**data, "cutoff": cutoff}).strip() or "Nothing is known."
            user.set(*events.cut(p["person"], cutoff))
            out.update(zip([(p["person"], c) for c in categories], person_yes(model, tok, yesno, tok.encode(HEAD + text), questions)))
    user.memory = None
    return pd.Series(out, name="probability").rename_axis(["person", "category"])


def predict(data, write_persona) -> pd.DataFrame:
    name, start, people = data["model"], time.time(), data["people"]
    fake = data["cutoff"] - pd.Timedelta(days=data["period_days"])
    first = fake - pd.Timedelta(days=data["period_days"] * CUTOFFS)  # earliest training cutoff: pretraining reads only before it
    open_people = (people[people["split"] == "open"] if "split" in people else people).drop(columns="split", errors="ignore")
    test_people = people[people["split"] == "test"] if "split" in people else people
    torch.manual_seed(0)
    model, tok, yesno = load_model(name)
    seen = data["history"][data["history"]["person"].isin(open_people["person"]) & (data["history"]["date"] < first)]
    top = list(dict.fromkeys(list(data["categories"]) + list(seen["category"].value_counts().index)))[: VOCAB - 3]
    events = Events(data["history"], {c: i + 3 for i, c in enumerate(top)})
    user = UserLLM(model)
    key = hashlib.sha256(f"user_llm {name} {fake:%Y-%m-%d} {CUTOFFS} {EVENTS} {D} {LAYERS} {XLAYERS} {PRE_STEPS} {LR} {ACCUMULATE} "
                         f"{sorted(open_people['person'])}".encode()).hexdigest()[:16]
    path = ADAPTERS / f"user-llm-{key}.pt"
    if path.exists():
        user.load_state_dict(torch.load(path)); user.eval()
        summary = {"weights": str(path), "loaded": True}
    else:
        summary = {"weights": str(path), "loaded": False, **pretrain(user, events, list(open_people["person"]), first),
                   **train(user, model, yesno, events, examples(data, write_persona, tok, open_people, fake))}
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in user.state_dict().items()}, path)
    fit = answers(user, model, tok, yesno, events, {**data, "history": data["history"][data["history"]["date"] < fake]}, write_persona, open_people, fake)
    apply, info = calibrator(data.get("calibrator") or "percategory-own-rate", fit, data, list(open_people["person"]), fake)
    test = answers(user, model, tok, yesno, events, data, write_persona, test_people, data["cutoff"]).reset_index()
    out = test.assign(probability=np.clip(apply(test), 0, 1))
    pd.concat([fit.reset_index().assign(set="open", asof=fake), test.assign(set="test", asof=data["cutoff"])]).to_parquet(
        path.with_name(path.stem + "-raw.parquet"))  # raw P(yes) before calibration, for 0 USD calibration follow-ups
    del model, user
    torch.cuda.empty_cache()
    out.attrs.update(cost=machine_cost(name, start), fallback_people=0, calls={},
                     calibration={**info, "calibrator": data.get("calibrator"), "n_fit": len(open_people), "fake_cutoff": f"{fake:%Y-%m-%d}",
                                  "user_llm": summary})
    return out
