"""Sabit tahminci: herkese, her kategoride aynı olasılığı verir.
Girdi: veri (yukle() sözlüğü; yalnız kisiler, gecmis, kategoriler, kesim, donem_gun okunur), persona_yaz (kullanılmaz).
Çıktı: kişi × kategori ızgarası, sütunlar: kisi, kategori, olasilik.
Sayı, kesimden önceki son donem_gun günde (hedef dönemle aynı uzunlukta pencere) "en az bir alım" yapılan kişi × kategori hücrelerinin payıdır.
kisiler'de `bolum` sütunu varsa oran yalnız `acik` kişilerden ölçülür (test kişileri ayara girmez), tahmin herkese verilir."""
import pandas as pd


def tahmin(veri, persona_yaz=None) -> pd.DataFrame:
    k, gecmis, kategoriler = veri["kisiler"], veri["gecmis"], veri["kategoriler"]
    kisiler = k["kisi"]
    acik = k.loc[k["bolum"] == "acik", "kisi"] if "bolum" in k else kisiler
    son = gecmis[gecmis["tarih"] >= veri["kesim"] - pd.Timedelta(days=veri["donem_gun"])]
    son = son[son["kategori"].isin(kategoriler) & son["kisi"].isin(acik)]
    alan_hucre = son[["kisi", "kategori"]].drop_duplicates().shape[0]
    oran = alan_hucre / (len(acik) * len(kategoriler))
    izgara = pd.MultiIndex.from_product([kisiler, kategoriler], names=["kisi", "kategori"])
    return izgara.to_frame(index=False).assign(olasilik=oran)
