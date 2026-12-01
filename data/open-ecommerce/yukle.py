"""Open E-Commerce 1.0 (Berke ve ark. 2024): 5.027 ABD'li Amazon müşterisinin 2018-2022 alımları ve anketi.
Girdi: ham/amazon-purchases.csv ve ham/survey.csv (indirme: README.md).
Çıktı: yukle(kesim=None) -> {kisiler, gecmis, hedef, olaylar, kategoriler, kesim, donem_gun}. kisiler["bolum"]: acik ya da test (kimliğe göre sabit). Soru: kişi, kesimden sonraki 84 günde bu kategoriden aldı mı?
"""
import hashlib
from pathlib import Path

import pandas as pd

HAM = Path(__file__).parent / "ham"
KESIM = "2022-07-01"                # varsayılan kesim; bundan öncesi geçmiş
DONEM_GUN = 84                      # hedef penceresi: kesimden sonraki 12 hafta
KATEGORI_SAYISI = 20                # geçmişte en çok farklı kişinin aldığı kategoriler

ALIM = {"Survey ResponseID": "kisi", "Order Date": "tarih", "Category": "kategori", "Title": "baslik",
        "Purchase Price Per Unit": "fiyat", "Quantity": "adet"}

# Tarihli gerçek olaylar (veriden değil, takvimden). Kesimden sonrakiler de önceden duyurulmuş günlerdir.
OLAYLAR = [("2020-03-13", "COVID-19: ABD ulusal acil durum ilanı")] + [
    (t, "Amazon Prime Day") for t in ["2018-07-16", "2019-07-15", "2020-10-13", "2021-06-21", "2022-07-12", "2022-10-11"]] + [
    (t, "Black Friday") for t in ["2018-11-23", "2019-11-29", "2020-11-27", "2021-11-26", "2022-11-25"]]


def yukle(kesim=None):
    kesim = pd.Timestamp(kesim or KESIM)
    alim = pd.read_csv(HAM / "amazon-purchases.csv", usecols=list(ALIM), parse_dates=["Order Date"]).rename(columns=ALIM)
    alim = alim.dropna(subset=["kategori"])  # satırların %5'inde kategori yok
    bitis = kesim + pd.Timedelta(days=DONEM_GUN)

    # Tam gözlenen kişiler: verisini pencere bittikten sonra dışa aktarmış (son alımı bitişte ya da sonra)
    # ve kesimden önce en az bir alımı var. Yoksa "almadı" ile "verisi kesilmiş" ayırt edilemez.
    son, ilk = alim.groupby("kisi")["tarih"].max(), alim.groupby("kisi")["tarih"].min()
    tam = son.index[(son >= bitis) & (ilk < kesim)]
    alim = alim[alim["kisi"].isin(tam)]

    # Anket sütunları ham adlarıyla kalır (Q-demos-age ...); anket kesimden sonra, 2022 sonunda dolduruldu.
    kisiler = pd.read_csv(HAM / "survey.csv").rename(columns={"Survey ResponseID": "kisi"})
    kisiler = kisiler[kisiler["kisi"].isin(tam)].sort_values("kisi").reset_index(drop=True)
    # Bölüm kişi kimliğinin özetinden gelir: kesim ya da kişi kümesi değişse de aynı kişi aynı bölümde kalır.
    kisiler["bolum"] = ["test" if hashlib.md5(k.encode()).digest()[0] % 2 else "acik" for k in kisiler["kisi"]]

    gecmis = alim[alim["tarih"] < kesim].sort_values(["kisi", "tarih"]).reset_index(drop=True)
    kategoriler = sorted(gecmis.groupby("kategori")["kisi"].nunique().nlargest(KATEGORI_SAYISI).index)

    pencere = alim[(alim["tarih"] >= kesim) & (alim["tarih"] < bitis)]
    alanlar = set(zip(pencere["kisi"], pencere["kategori"]))
    hedef = pd.MultiIndex.from_product([kisiler["kisi"], kategoriler], names=["kisi", "kategori"]).to_frame(index=False)
    hedef["aldi"] = [int(cift in alanlar) for cift in zip(hedef["kisi"], hedef["kategori"])]

    olaylar = pd.DataFrame(OLAYLAR, columns=["tarih", "olay"]).sort_values("tarih").reset_index(drop=True)
    olaylar["tarih"] = pd.to_datetime(olaylar["tarih"])
    return {"kisiler": kisiler, "gecmis": gecmis, "hedef": hedef, "olaylar": olaylar,
            "kategoriler": kategoriler, "kesim": kesim, "donem_gun": DONEM_GUN}


if __name__ == "__main__":
    for ad, deger in yukle().items():
        print(f"\n{ad}:", f"{deger.shape}\n{deger.head(3).to_string()}" if isinstance(deger, pd.DataFrame) else deger)
