"""Dünya modeli: kişilerin isteğine (talep) iş kısıtlarını uygular; LLM yok, hepsi aritmetik.
Girdi: talep (kisi, kategori, olasilik), kisitlar (sözlük; boşsa talep aynen döner).
Çıktı: aynı tablo, olasilik = gerçekleşen alım olasılığı.
Şimdilik tek kısıt: {"stok": {kategori: adet}}. Beklenen alıcı sayısı stoğu aşarsa
o kategoride herkesin olasılığı aynı oranda küçülür (kim önce gelir bilmiyoruz: varsayım)."""
import pandas as pd


def uygula(talep: pd.DataFrame, kisitlar: dict) -> pd.DataFrame:
    sonuc = talep.copy()
    for kategori, adet in kisitlar.get("stok", {}).items():
        satirlar = sonuc["kategori"] == kategori
        beklenen = sonuc.loc[satirlar, "olasilik"].sum()
        if beklenen > adet:
            sonuc.loc[satirlar, "olasilik"] *= adet / beklenen
    return sonuc
