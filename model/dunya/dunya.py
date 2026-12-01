"""Dünya modeli: kişilerin isteğine (talep) iş kısıtlarını uygular; LLM yok, hepsi aritmetik.
Girdi: talep (kisi, kategori, olasilik), kisitlar (sözlük; boşsa talep aynen döner). Çıktı: aynı tablo,
olasilik = gerçekleşen alım olasılığı. Her kısıt olasılığı [0,1] aralığında bir çarpanla küçültür, büyütmez.
Sıra (KISITLAR sırası): fiyat tabanı -> bütçe -> stok -> kargo -> iade (önce kişi ister, sonra satıcı verir, en son geri gönderir).
veriden_kisitlar(veri) yalnız geçmişten gerçekten çıkan parametreleri verir; geri kalanı açıkça varsayımdır."""
import pandas as pd

# Sitede gösterilecek tablo: kısıt | ne yapar | parametre nereden | basitleştirme | veriyle sınanabilir mi
KISITLAR = {
    "fiyat_tabani": {
        "ne": "Kategoride taban fiyat ortalama birim fiyatın üstündeyse olasılık fiyat/taban oranında düşer.",
        "parametre": "taban {kategori: $}: VARSAYIM (senaryo). kategori_fiyati: VERİDEN (ortalama birim fiyat).",
        "basitlestirme": "Birim esneklik: kişi kategoriye aynı parayı ayırır; kategori tek fiyatlı sayılır.",
        "sinama": "Hayır: veride taban fiyat uygulaması yok, yalnız fiyatlar var."},
    "butce": {
        "ne": "Kişinin beklenen harcaması bütçesini aşarsa o kişinin tüm olasılıkları aynı oranda küçülür.",
        "parametre": "butce {kisi: $} ve kategori_harcamasi {kategori: $}: VERİDEN (geçmişte dönem uzunluğundaki pencerelerin ortalaması).",
        "basitlestirme": "Bütçe vekili = geçmiş ortalama harcama; gelir/kredi bilinmiyor; bütçesi bilinmeyen kişi kısıtsız.",
        "sinama": "Kısmen: uygulanınca skor iyileşiyor mu bakılabilir (hedefi görmeden)."},
    "stok": {
        "ne": "Kategoride beklenen alıcı sayısı stoğu aşarsa o kategoride herkesin olasılığı aynı oranda küçülür.",
        "parametre": "stok {kategori: adet}: VARSAYIM; verilmezse kısıt yok.",
        "basitlestirme": "Kim önce gelir bilinmiyor; alıcı başına tek adet.",
        "sinama": "Hayır: veride stok kaydı yok."},
    "kargo": {
        "ne": "Dönemdeki toplam beklenen teslimat kapasiteyi aşarsa herkesin olasılığı aynı oranda küçülür.",
        "parametre": "kargo (tek sayı, teslimat): VARSAYIM; verilmezse kısıt yok.",
        "basitlestirme": "Kişi × kategori başına tek paket; kapasite dönem toplamı, günlük ya da eyalet bazlı değil.",
        "sinama": "Hayır: veride kapasite ya da teslim süresi yok."},
    "iade": {
        "ne": "Net alım = alım × (1 - iade oranı); olasılık iade oranı kadar düşer.",
        "parametre": "iade {kategori: oran 0-1}: VARSAYIM; verilmezse kısıt yok.",
        "basitlestirme": "Hücrede tek alım varsayılır (birden çok alımda 'en az biri kalır' olasılığı daha yüksek olurdu).",
        "sinama": "Hayır: veri sipariş geçmişi, iade kaydı yok; hedef brüt alım. Skorlamada kapalı tutulmalı."},
}


def veriden_kisitlar(veri) -> dict:
    """Geçmişten çıkanlar: kategori ortalama birim fiyatı, alıcı başına bir dönemlik (donem_gun) kategori harcaması, kişi bütçesi."""
    gun, g = veri["donem_gun"], veri["gecmis"][veri["gecmis"]["kategori"].isin(veri["kategoriler"])]
    g = g.assign(tutar=g["fiyat"] * g.get("adet", 1), pencere=(g["tarih"] - g["tarih"].min()).dt.days // gun)
    hucre = g.groupby(["kisi", "kategori", "pencere"])["tutar"].sum()  # bir kişinin bir pencerede kategori harcaması
    pencere_sayisi = (g["tarih"].max() - g["tarih"].min()).days / gun
    return {"kategori_fiyati": g.groupby("kategori")["fiyat"].mean().round(2).to_dict(),
            "kategori_harcamasi": hucre.groupby("kategori").mean().round(2).to_dict(),
            "butce": (g.groupby("kisi")["tutar"].sum() / max(pencere_sayisi, 1)).round(2).to_dict()}


def uygula(talep: pd.DataFrame, kisitlar: dict) -> pd.DataFrame:
    sonuc = talep.copy()
    kategori, p = sonuc["kategori"], "olasilik"

    for kat, taban in kisitlar.get("fiyat_tabani", {}).items():  # 1. fiyat tabanı
        fiyat = kisitlar["kategori_fiyati"][kat]
        if taban > fiyat:
            sonuc.loc[kategori == kat, p] *= fiyat / taban

    if "butce" in kisitlar:  # 2. bütçe: beklenen harcama = sum(olasılık × kategori harcaması)
        harcama = (kategori.map(kisitlar["kategori_harcamasi"]).fillna(0) * sonuc[p]).groupby(sonuc["kisi"]).transform("sum")
        sonuc[p] *= (sonuc["kisi"].map(kisitlar["butce"]) / harcama).clip(upper=1).fillna(1)

    for kat, adet in kisitlar.get("stok", {}).items():  # 3. stok
        beklenen = sonuc.loc[kategori == kat, p].sum()
        if beklenen > adet:
            sonuc.loc[kategori == kat, p] *= max(adet, 0) / beklenen

    if "kargo" in kisitlar and sonuc[p].sum() > kisitlar["kargo"]:  # 4. kargo kapasitesi
        sonuc[p] *= max(kisitlar["kargo"], 0) / sonuc[p].sum()

    for kat, oran in kisitlar.get("iade", {}).items():  # 5. iade: net alım
        sonuc.loc[kategori == kat, p] *= 1 - min(max(oran, 0), 1)
    return sonuc
