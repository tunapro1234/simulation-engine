"""Open E-Commerce 1.0 (Berke ve ark. 2024): 5.027 ABD'li Amazon müşterisinin 2018-2022 alımları ve anketi.
Girdi: ham/amazon-purchases.csv ve ham/survey.csv (indirme: README.md).
Çıktı: yukle() -> {kisiler, gecmis, hedef, olaylar}; soru: kişi, kesimden sonraki 6 ayda bu kategoriden aldı mı?
"""
from pathlib import Path

import pandas as pd

HAM = Path(__file__).parent / "ham"
KESIM = "2022-07-01"   # bundan öncesi geçmiş
BITIS = "2023-01-01"   # hedef penceresi: [KESIM, BITIS)
KATEGORI_SAYISI = 20   # geçmişte en çok farklı kişinin aldığı kategoriler

ANKET = {"Survey ResponseID": "kisi", "Q-demos-age": "yas", "Q-demos-gender": "cinsiyet",
         "Q-demos-education": "egitim", "Q-demos-income": "gelir", "Q-demos-race": "irk",
         "Q-demos-hispanic": "hispanik", "Q-demos-state": "eyalet", "Q-amazon-use-hh-size": "hane",
         "Q-amazon-use-how-oft": "siklik"}
ALIM = {"Survey ResponseID": "kisi", "Order Date": "tarih", "Category": "kategori", "Title": "baslik",
        "Purchase Price Per Unit": "fiyat", "Quantity": "adet"}

# Tarihli gerçek olaylar (veriden değil, takvimden). Kesimden sonrakiler de önceden duyurulmuş günlerdir.
OLAYLAR = [("2020-03-13", "COVID-19: ABD ulusal acil durum ilanı")] + [
    (t, "Amazon Prime Day") for t in ["2018-07-16", "2019-07-15", "2020-10-13", "2021-06-21", "2022-07-12", "2022-10-11"]] + [
    (t, "Black Friday") for t in ["2018-11-23", "2019-11-29", "2020-11-27", "2021-11-26", "2022-11-25"]]


def yukle():
    alim = pd.read_csv(HAM / "amazon-purchases.csv", usecols=list(ALIM)).rename(columns=ALIM)
    alim = alim.dropna(subset=["kategori"])  # satırların %5'inde kategori yok

    # Tam gözlenen kişiler: dışa aktarımı pencere bittikten sonra yapılmış (son alımı BITIS ya da sonrası)
    # ve kesimden önce en az bir alımı var. Yoksa "almadı" ile "verisi kesilmiş" ayırt edilemez.
    son, ilk = alim.groupby("kisi")["tarih"].max(), alim.groupby("kisi")["tarih"].min()
    tam = son.index[(son >= BITIS) & (ilk < KESIM)]
    alim = alim[alim["kisi"].isin(tam)]

    kisiler = pd.read_csv(HAM / "survey.csv", usecols=list(ANKET)).rename(columns=ANKET)
    kisiler = kisiler[kisiler["kisi"].isin(tam)].sort_values("kisi").reset_index(drop=True)

    gecmis = alim[alim["tarih"] < KESIM].sort_values(["kisi", "tarih"]).reset_index(drop=True)
    kategoriler = gecmis.groupby("kategori")["kisi"].nunique().nlargest(KATEGORI_SAYISI).index

    pencere = alim[(alim["tarih"] >= KESIM) & (alim["tarih"] < BITIS)]
    alanlar = set(zip(pencere["kisi"], pencere["kategori"]))
    hedef = pd.MultiIndex.from_product([kisiler["kisi"], kategoriler], names=["kisi", "kategori"]).to_frame(index=False)
    hedef["aldi"] = [int(cift in alanlar) for cift in zip(hedef["kisi"], hedef["kategori"])]

    olaylar = pd.DataFrame(OLAYLAR, columns=["tarih", "olay"]).sort_values("tarih").reset_index(drop=True)
    return {"kisiler": kisiler, "gecmis": gecmis, "hedef": hedef, "olaylar": olaylar}


if __name__ == "__main__":
    for ad, tablo in yukle().items():
        print(f"\n{ad}: {tablo.shape}\n{tablo.head(3).to_string()}")
