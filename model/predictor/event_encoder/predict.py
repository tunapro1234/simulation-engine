"""Event encoder with a small head, no LLM: the control for user_llm (0702). The same encoder, features and next-event
pretraining as user_llm (imported from it), then a linear head on the encoder's last position gives one logit per category,
trained with the encoder on user_llm's labels (open people at the fake cutoffs, "bought in the next period_days"); the raw
P = sigmoid(logit) is then calibrated exactly as in user_llm (percategory-own-rate on open people at the fake cutoff).
If this matches LightGBM, the LLM in user_llm adds language, not signal (omega-main's report 5, section 5).
Honesty as user_llm: pretraining reads open people's events before the earliest training cutoff; every label window ends by
the fake cutoff; test people and target are never read. Runs on any CUDA GPU in minutes (local RTX 3060: 0 USD).
Input: data (people, history, categories, cutoff, period_days), write_persona (unused: no text).
Output: test people x categories, columns person, category, probability; attrs cost, fallback_people 0, calls {},
calibration (the fitted numbers plus a training summary). Raw P beside the weights in ADAPTERS as event-encoder-<key>-raw.parquet."""
import hashlib, time, types
import numpy as np
import pandas as pd
import torch
from torch import nn
from model.predictor.lightgbm.predict import bought_in
from model.predictor.llm_calibrated.predict import calibrator
from model.predictor.user_llm.predict import ADAPTERS, CUTOFFS, D, VOCAB, Encoder, Events, pretrain

EPOCHS, BATCH, LR, WD = 3, 32, 1e-3, 0.1


def cuts(events, people, asof):
    x, pad = zip(*(events.cut(p, asof) for p in people))
    return torch.as_tensor(np.stack(x), device="cuda"), torch.as_tensor(np.stack(pad), device="cuda")


def logits(encoder, head, x, pad):
    h = encoder(x, pad)
    return head(h[torch.arange(len(x), device="cuda"), (~pad).sum(1) - 1])  # the last real position (start token if no events)


def raw(encoder, head, events, people, asof, categories) -> pd.Series:
    out = []
    with torch.no_grad():
        for i in range(0, len(people), 256):
            out.append(torch.sigmoid(logits(encoder, head, *cuts(events, people[i:i + 256], asof))).cpu().numpy())
    p = np.concatenate(out)
    return pd.Series(p.ravel(), index=pd.MultiIndex.from_product([people, categories], names=["person", "category"]), name="probability")


def predict(data, write_persona=None) -> pd.DataFrame:
    start, people, categories, days = time.time(), data["people"], list(data["categories"]), data["period_days"]
    fake = data["cutoff"] - pd.Timedelta(days=days)
    first = fake - pd.Timedelta(days=days * CUTOFFS)
    open_people = (people[people["split"] == "open"] if "split" in people else people).drop(columns="split", errors="ignore")
    test_people = people[people["split"] == "test"] if "split" in people else people
    torch.manual_seed(0)
    names = list(open_people["person"])
    history = data["history"]
    seen = history[history["person"].isin(names) & (history["date"] < first)]
    top = list(dict.fromkeys(categories + list(seen["category"].value_counts().index)))[: VOCAB - 3]
    events = Events(history, {c: i + 3 for i, c in enumerate(top)})
    encoder, head = Encoder().cuda(), nn.Linear(D, len(categories)).cuda()
    key = hashlib.sha256(f"event_encoder {fake:%Y-%m-%d} {CUTOFFS} {EPOCHS} {BATCH} {LR} {sorted(names)}".encode()).hexdigest()[:16]
    path = ADAPTERS / f"event-encoder-{key}.pt"
    summary = {"weights": str(path), **pretrain(types.SimpleNamespace(encoder=encoder), events, names, first)}
    # training rows: every open person at each fake cutoff fake - k x days, labels from the window [c, c + days), all before fake
    rows = []
    for k in range(1, CUTOFFS + 1):
        c = fake - pd.Timedelta(days=days * k)
        y = bought_in(history[history["date"] < fake], names, categories, c, c + pd.Timedelta(days=days))
        rows += [(p, c, [float(y[(p, q)]) for q in categories]) for p in names]
    params = list(encoder.parameters()) + list(head.parameters())
    opt, steps = torch.optim.AdamW(params, lr=LR, weight_decay=WD), EPOCHS * (len(rows) // BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, steps // 10)) * 0.5 * (1 + np.cos(np.pi * min(s, steps) / steps)))
    rng, losses, t = np.random.default_rng(0), [], time.time()
    encoder.train()
    for epoch in range(EPOCHS):
        order = rng.permutation(len(rows))
        for b in range(len(rows) // BATCH):
            batch = [rows[i] for i in order[b * BATCH:(b + 1) * BATCH]]
            x, pad = zip(*(events.cut(p, c) for p, c, _ in batch))
            x, pad = torch.as_tensor(np.stack(x), device="cuda"), torch.as_tensor(np.stack(pad), device="cuda")
            loss = nn.functional.binary_cross_entropy_with_logits(logits(encoder, head, x, pad), torch.tensor([r[2] for r in batch], device="cuda"))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); losses.append(loss.item())
        print(f"event_encoder: epoch {epoch + 1}/{EPOCHS} loss {np.mean(losses[-(len(rows) // BATCH):]):.4f} {time.time() - t:.0f} s", flush=True)
    encoder.eval()
    summary.update(examples=len(rows), train_seconds=round(time.time() - t), loss_first_epoch=float(np.mean(losses[: len(rows) // BATCH])),
                   loss_last_epoch=float(np.mean(losses[-(len(rows) // BATCH):])))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"encoder": encoder.state_dict(), "head": head.state_dict()}, path)
    fit = raw(encoder, head, events, names, fake, categories)
    apply, info = calibrator(data.get("calibrator") or "percategory-own-rate", fit, data, names, fake)
    test = raw(encoder, head, events, list(test_people["person"]), data["cutoff"], categories).reset_index()
    out = test.assign(probability=np.clip(apply(test), 0, 1))
    pd.concat([fit.reset_index().assign(set="open", asof=fake), test.assign(set="test", asof=data["cutoff"])]).to_parquet(
        path.with_name(path.stem + "-raw.parquet"))
    out.attrs.update(cost={"gpu": torch.cuda.get_device_name(), "gpu_seconds": round(time.time() - start, 1), "usd": 0.0},
                     fallback_people=0, calls={},
                     calibration={**info, "calibrator": data.get("calibrator"), "n_fit": len(names), "fake_cutoff": f"{fake:%Y-%m-%d}", "event_encoder": summary})
    return out
