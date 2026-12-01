"""Sahte veri: gerçek yukle() gelene kadar hattı denemek için aynı biçimde küçük bir sözlük üretir.
Çıktı anahtarları: kisiler, gecmis, hedef, olaylar, kategoriler, kesim, donem_gun. Koş: python model/sahte.py"""
import numpy as np
import pandas as pd


def yukle(n_kisi=50, n_kategori=5, tohum=0) -> dict:
    r = np.random.default_rng(tohum)
    kisi = [f"k{i:03d}" for i in range(n_kisi)]
    kategoriler = [f"kat{j}" for j in range(n_kategori)]
    kisiler = pd.DataFrame({"kisi": kisi, "yas": r.choice(["18-24", "25-34", "35-44", "45+"], n_kisi)})
    n = n_kisi * 30
    gecmis = pd.DataFrame({
        "kisi": r.choice(kisi, n), "kategori": r.choice(kategoriler, n),
        "tarih": pd.Timestamp("2019-08-31") - pd.to_timedelta(r.integers(0, 600, n), unit="D"),
        "fiyat": r.gamma(2, 12, n).round(2)})
    hedef = pd.MultiIndex.from_product([kisi, kategoriler], names=["kisi", "kategori"]).to_frame(index=False)
    hedef["aldi"] = (r.random(len(hedef)) < 0.25).astype(int)
    return {"kisiler": kisiler, "gecmis": gecmis, "hedef": hedef, "kategoriler": kategoriler,
            "kesim": pd.Timestamp("2019-09-01"), "donem_gun": 84,
            "olaylar": pd.DataFrame({"tarih": [], "olay": []})}


if __name__ == "__main__":
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from tahminci.sabit.tahmin import tahmin
    from dunya.dunya import uygula, veriden_kisitlar
    veri = yukle()
    t = tahmin(veri)
    print(t.head(3), len(t), "satır")
    print("stok kısıtıyla kat0 toplamı:", uygula(t, {"stok": {"kat0": 5}}).query("kategori=='kat0'").olasilik.sum())
    hepsi = {**veriden_kisitlar(veri), "fiyat_tabani": {"kat1": 40}, "stok": {"kat0": 5}, "kargo": 40, "iade": {"kat2": 0.2}}
    print("beş kısıt birlikte, toplam beklenen alım:", t.olasilik.sum(), "->", round(uygula(t, hepsi).olasilik.sum(), 2))
