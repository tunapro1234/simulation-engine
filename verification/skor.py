"""Puanlama: bir tahmin tablosunu gerçekleşen alımlarla karşılaştırır.
Girdi: tahmin (kisi, kategori, olasilik), hedef (kisi, kategori, aldi 0/1), isteğe bağlı sabit (sabit tahmincinin tablosu).
Kişi seçimi (ör. yalnız test kişileri) çağıranın işidir: tahmin ve hedef aynı kişileri içermeli.
Çıktı: sözlük. Üç ölçüt (brier, dogruluk, pay_hatasi), her biri %95 güven aralığıyla; sabit verildiyse
ona göre fark (tahmin - sabit, aynı kişilerle); ve sitenin çizeceği grafik verisi.
Güven aralığı kişileri yeniden örnekleyerek bulunur (bir kişinin hücreleri birbirine bağlı olduğu için)."""
import numpy as np
import pandas as pd

TEKRAR = 1000  # yeniden örnekleme sayısı
OLCUTLER = ["brier", "dogruluk", "pay_hatasi"]


def _matris(tablo, sutun):
    """Uzun tabloyu kişi × kategori matrisine çevirir; yinelenen hücrede pandas hata verir."""
    return tablo.pivot(index="kisi", columns="kategori", values=sutun).sort_index().sort_index(axis=1)


def _olc(P, Y):
    """brier: olasılık hatasının karesi (küçük iyi). dogruluk: 0.5 eşiğiyle isabet (büyük iyi).
    pay_hatasi: kategori başına beklenen alıcı payı ile gerçek pay arasındaki ortalama mutlak fark (küçük iyi)."""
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
        assert P.index.equals(Y.index) and P.columns.equals(Y.columns), "tahmin ızgarası hedefle aynı değil"
        assert P.notna().all().all() and Y.notna().all().all(), "eksik hücre var"
        assert ((P >= 0) & (P <= 1)).all().all(), "olasılık 0-1 dışında"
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

    # Grafik verisi. Kalibrasyon: tahminler 10 eşit aralığa bölünür; iyi tahminde tahmin ≈ gercek.
    kutu = np.minimum((P * 10).astype(int), 9)
    # Kime göndersem: modelin en yüksek olasılık verdiği %10 hücrede gerçek alım oranı (eşitlikte sıra rastgele).
    sira = np.lexsort((r.random(P.size), -P.ravel()))[:P.size // 10]
    sonuc["grafik"] = {
        "ilk_onda": {"model": float(Y.ravel()[sira].mean()), "taban": float(Y.mean())},
        "kategori": [{"kategori": str(k), "tahmin": float(p), "gercek": float(y)}
                     for k, p, y in zip(kategoriler, P.mean(0), Y.mean(0))],
        "kalibrasyon": [{"tahmin": float(P[kutu == b].mean()), "gercek": float(Y[kutu == b].mean()),
                         "n": int((kutu == b).sum())} for b in range(10) if (kutu == b).any()]}
    return sonuc
