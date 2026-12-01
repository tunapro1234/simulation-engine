"""Scoring: compares a prediction table with the purchases that really happened.
Input: tahmin (kisi, kategori, olasilik), hedef (kisi, kategori, aldi 0/1), optional sabit (the constant predictor's table).
Choosing people (e.g. test people only) is the caller's job: tahmin and hedef must hold the same people.
Output: a dict. Three measures (brier, dogruluk = accuracy, pay_hatasi = category share error), each with a 95% interval;
if sabit is given, the difference to it (prediction - constant, same people); and the data the site draws.
The interval comes from resampling people (one person's cells are not independent)."""
import numpy as np
import pandas as pd

TEKRAR = 1000  # number of resamples
OLCUTLER = ["brier", "dogruluk", "pay_hatasi"]


def _matris(tablo, sutun):
    """Turns the long table into a person × category matrix; pandas fails on duplicate cells."""
    return tablo.pivot(index="kisi", columns="kategori", values=sutun).sort_index().sort_index(axis=1)


def _olc(P, Y):
    """brier: squared probability error (lower is better). dogruluk: hit rate at a 0.5 threshold (higher is better).
    pay_hatasi: mean absolute gap between expected and real buyer share per category (lower is better)."""
    return np.array([((P - Y) ** 2).mean(), ((P >= 0.5) == (Y == 1)).mean(),
                     np.abs(P.mean(0) - Y.mean(0)).mean()])


def _aralik(deger, ornekler):
    alt, ust = np.percentile(ornekler, [2.5, 97.5], axis=0)
    return {ad: {"deger": float(d), "alt": float(a), "ust": float(u)}
            for ad, d, a, u in zip(OLCUTLER, deger, alt, ust)}


def skorla(tahmin, hedef, sabit=None) -> dict:
    Y = _matris(hedef, "aldi")
    tablolar = [_matris(t, "olasilik") for t in ([tahmin] if sabit is None else [tahmin, sabit])]
    for P in tablolar:
        assert P.index.equals(Y.index) and P.columns.equals(Y.columns), "prediction grid differs from the target grid"
        assert P.notna().all().all() and Y.notna().all().all(), "missing cells"
        assert ((P >= 0) & (P <= 1)).all().all(), "probability outside 0-1"
    kategoriler, Y = list(Y.columns), Y.to_numpy(float)
    P, *S = [t.to_numpy(float) for t in tablolar]

    r = np.random.default_rng(0)
    secimler = [r.integers(0, len(Y), len(Y)) for _ in range(TEKRAR)]
    sonuc = {"n_kisi": len(Y), "n_kategori": len(kategoriler), "alim_orani": float(Y.mean()),
             **_aralik(_olc(P, Y), [_olc(P[i], Y[i]) for i in secimler])}
    if S:
        sonuc["sabit"] = _aralik(_olc(S[0], Y), [_olc(S[0][i], Y[i]) for i in secimler])
        sonuc["sabite_gore_fark"] = _aralik(_olc(P, Y) - _olc(S[0], Y),
                                            [_olc(P[i], Y[i]) - _olc(S[0][i], Y[i]) for i in secimler])

    # Chart data. Calibration: predictions in 10 equal bins; for a good model, predicted ≈ actual.
    kutu = np.minimum((P * 10).astype(int), 9)
    # Who to target: real purchase rate in the model's top 10% cells (ties broken at random).
    sira = np.lexsort((r.random(P.size), -P.ravel()))[:P.size // 10]
    sonuc["grafik"] = {
        "ilk_onda": {"model": float(Y.ravel()[sira].mean()), "taban": float(Y.mean())},
        "kategori": [{"kategori": str(k), "tahmin": float(p), "gercek": float(y)}
                     for k, p, y in zip(kategoriler, P.mean(0), Y.mean(0))],
        "kalibrasyon": [{"tahmin": float(P[kutu == b].mean()), "gercek": float(Y[kutu == b].mean()),
                         "n": int((kutu == b).sum())} for b in range(10) if (kutu == b).any()]}
    return sonuc
