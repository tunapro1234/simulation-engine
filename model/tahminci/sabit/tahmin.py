"""Sabit tahminci: herkese, her kategoride aynı olasılığı verir.
Girdi: veri (yukle() sözlüğü; yalnız kisiler, gecmis, kategoriler, kesim, donem_gun okunur), persona_yaz (kullanılmaz).
Çıktı: kişi × kategori ızgarası, sütunlar: kisi, kategori, olasilik.
Sayı, kesimden önceki son donem_gun günde (hedef dönemle aynı uzunlukta pencere) "en az bir alım" yapılan kişi × kategori hücrelerinin payıdır."""
import pandas as pd


def tahmin(veri, persona_yaz=None) -> pd.DataFrame:
    kisiler, gecmis, kategoriler = veri["kisiler"]["kisi"], veri["gecmis"], veri["kategoriler"]
    son = gecmis[gecmis["tarih"] >= veri["kesim"] - pd.Timedelta(days=veri["donem_gun"])]
    son = son[son["kategori"].isin(kategoriler) & son["kisi"].isin(kisiler)]
    alan_hucre = son[["kisi", "kategori"]].drop_duplicates().shape[0]
    oran = alan_hucre / (len(kisiler) * len(kategoriler))
    izgara = pd.MultiIndex.from_product([kisiler, kategoriler], names=["kisi", "kategori"])
    return izgara.to_frame(index=False).assign(olasilik=oran)
