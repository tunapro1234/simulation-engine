"""LightGBM tahminci: kişinin geçmiş alımlarından, her kategoride önümüzdeki GUN günde en az bir alım olasılığını tahmin eder.
Eğitim etiketi geçmişin kendisinden gelir: kesimi GUN gün geri alıp "sonraki GUN günde aldı mı"yı öğrenir, sonra gerçek kesimde tahmin eder.
Girdi: veri (yukle() sözlüğü; yalnız kisiler, gecmis, kategoriler okunur, hedef okunmaz), persona_yaz (kullanılmaz).
Çıktı: kişi × kategori ızgarası, sütunlar: kisi, kategori, olasilik."""
import lightgbm as lgb
import pandas as pd

GUN = 84  # hedef dönemin uzunluğu (12 hafta)
YIL = pd.Timedelta(days=365)
AYARLAR = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 15, "seed": 0, "deterministic": True, "verbose": -1}
TUR = 200  # ağaç sayısı


def ozellikler(gecmis, kisiler, kategoriler, kesim) -> pd.DataFrame:
    """Kesime kadarki (kesim dahil) alımlardan kişi × kategori başına birkaç sayı çıkarır."""
    g = gecmis[(gecmis["tarih"] <= kesim) & gecmis["kisi"].isin(kisiler) & gecmis["kategori"].isin(kategoriler)]
    gun = pd.Timedelta(days=GUN)

    def say(bas, son):  # (bas, son] aralığında kişi × kategori alım sayısı
        p = g[(g["tarih"] > bas) & (g["tarih"] <= son)]
        return p.groupby(["kisi", "kategori"]).size()

    izgara = pd.MultiIndex.from_product([kisiler, kategoriler], names=["kisi", "kategori"])
    o = pd.DataFrame(index=izgara)
    o["son_84_gun"] = say(kesim - gun, kesim)
    o["son_365_gun"] = say(kesim - YIL, kesim)
    o["tum_gecmis"] = g.groupby(["kisi", "kategori"]).size()
    o["gecen_yil_ayni_donem"] = say(kesim - YIL, kesim - YIL + gun)  # mevsim: bir yıl önceki hedef penceresi
    o = o.fillna(0)
    son_alim = g.groupby(["kisi", "kategori"])["tarih"].max()
    o["son_alimdan_gun"] = (kesim - son_alim).dt.days.reindex(izgara).fillna(9999)
    o["kisi_son_84_toplam"] = o.groupby(level="kisi")["son_84_gun"].transform("sum")
    o["kategori_alici_payi"] = (o["son_84_gun"] > 0).groupby(level="kategori").transform("mean")
    return o


def aldi_mi(gecmis, kisiler, kategoriler, bas, son) -> pd.Series:
    """(bas, son] aralığında kişi × kategoride en az bir alım var mı (0/1)."""
    p = gecmis[(gecmis["tarih"] > bas) & (gecmis["tarih"] <= son)]
    alanlar = pd.MultiIndex.from_frame(p[["kisi", "kategori"]].drop_duplicates())
    izgara = pd.MultiIndex.from_product([kisiler, kategoriler], names=["kisi", "kategori"])
    return pd.Series(izgara.isin(alanlar).astype(int), index=izgara)


def tahmin(veri, persona_yaz=None) -> pd.DataFrame:
    kisiler, gecmis, kategoriler = list(veri["kisiler"]["kisi"]), veri["gecmis"], list(veri["kategoriler"])
    kesim = gecmis["tarih"].max()
    sahte_kesim = kesim - pd.Timedelta(days=GUN)

    # 1) Eğitim: sahte kesime kadarki geçmişten özellik, sonraki GUN günden etiket.
    X = ozellikler(gecmis, kisiler, kategoriler, sahte_kesim)
    y = aldi_mi(gecmis, kisiler, kategoriler, sahte_kesim, kesim)
    model = lgb.train(AYARLAR, lgb.Dataset(X.to_numpy(), y.to_numpy()), num_boost_round=TUR)

    # 2) Tahmin: aynı özellikler, bu kez gerçek kesime kadarki tüm geçmişle.
    X_simdi = ozellikler(gecmis, kisiler, kategoriler, kesim)
    sonuc = X_simdi.index.to_frame(index=False)
    sonuc["olasilik"] = model.predict(X_simdi.to_numpy())
    return sonuc
