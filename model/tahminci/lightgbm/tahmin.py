"""LightGBM tahminci: kişinin geçmiş alımlarından, her kategoride kesimden sonraki donem_gun günde en az bir alım olasılığını tahmin eder.
Eğitim etiketi geçmişin kendisinden gelir: kesimi donem_gun gün geri alıp "sonraki donem_gun günde aldı mı"yı öğrenir, sonra gerçek kesimde tahmin eder.
Girdi: veri (yukle() sözlüğü; yalnız kisiler, gecmis, kategoriler, kesim, donem_gun okunur; hedef okunmaz), persona_yaz (kullanılmaz).
Çıktı: kişi × kategori ızgarası, sütunlar: kisi, kategori, olasilik.
kisiler'de `bolum` sütunu varsa model yalnız `acik` kişilerle eğitilir; tahmin herkese (test dahil) verilir."""
import lightgbm as lgb
import pandas as pd

YIL = pd.Timedelta(days=365)
AYARLAR = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 15, "seed": 0, "deterministic": True, "verbose": -1}
TUR = 200  # ağaç sayısı


def ozellikler(gecmis, kisiler, kategoriler, kesim, gun) -> pd.DataFrame:
    """Kesimden önceki alımlardan kişi × kategori başına birkaç sayı çıkarır."""
    g = gecmis[(gecmis["tarih"] < kesim) & gecmis["kisi"].isin(kisiler) & gecmis["kategori"].isin(kategoriler)]

    def say(bas, son):  # [bas, son) aralığında kişi × kategori alım sayısı
        p = g[(g["tarih"] >= bas) & (g["tarih"] < son)]
        return p.groupby(["kisi", "kategori"]).size()

    izgara = pd.MultiIndex.from_product([kisiler, kategoriler], names=["kisi", "kategori"])
    o = pd.DataFrame(index=izgara)
    o["son_donem"] = say(kesim - gun, kesim)
    o["son_365_gun"] = say(kesim - YIL, kesim)
    o["tum_gecmis"] = g.groupby(["kisi", "kategori"]).size()
    o["gecen_yil_ayni_donem"] = say(kesim - YIL, kesim - YIL + gun)  # mevsim: bir yıl önceki hedef penceresi
    o = o.fillna(0)
    son_alim = g.groupby(["kisi", "kategori"])["tarih"].max()
    o["son_alimdan_gun"] = (kesim - son_alim).dt.days.reindex(izgara).fillna(9999)
    o["kisi_son_donem_toplam"] = o.groupby(level="kisi")["son_donem"].transform("sum")
    o["kategori_alici_payi"] = (o["son_donem"] > 0).groupby(level="kategori").transform("mean")
    return o


def aldi_mi(gecmis, kisiler, kategoriler, bas, son) -> pd.Series:
    """[bas, son) aralığında kişi × kategoride en az bir alım var mı (0/1)."""
    p = gecmis[(gecmis["tarih"] >= bas) & (gecmis["tarih"] < son)]
    alanlar = pd.MultiIndex.from_frame(p[["kisi", "kategori"]].drop_duplicates())
    izgara = pd.MultiIndex.from_product([kisiler, kategoriler], names=["kisi", "kategori"])
    return pd.Series(izgara.isin(alanlar).astype(int), index=izgara)


def tahmin(veri, persona_yaz=None) -> pd.DataFrame:
    kisiler, gecmis, kategoriler = list(veri["kisiler"]["kisi"]), veri["gecmis"], list(veri["kategoriler"])
    kesim, gun = veri["kesim"], pd.Timedelta(days=veri["donem_gun"])
    sahte_kesim = kesim - gun

    # 1) Eğitim: sahte kesime kadarki geçmişten özellik, sonraki donem_gun günden etiket.
    k = veri["kisiler"]
    egitim = list(k.loc[k["bolum"] == "acik", "kisi"]) if "bolum" in k else kisiler
    X = ozellikler(gecmis, egitim, kategoriler, sahte_kesim, gun)
    y = aldi_mi(gecmis, egitim, kategoriler, sahte_kesim, kesim)
    model = lgb.train(AYARLAR, lgb.Dataset(X.to_numpy(), y.to_numpy()), num_boost_round=TUR)

    # 2) Tahmin: aynı özellikler, bu kez gerçek kesime kadarki tüm geçmişle.
    X_simdi = ozellikler(gecmis, kisiler, kategoriler, kesim, gun)
    sonuc = X_simdi.index.to_frame(index=False)
    sonuc["olasilik"] = model.predict(X_simdi.to_numpy())
    return sonuc
