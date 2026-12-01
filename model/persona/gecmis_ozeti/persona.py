"""Geçmiş özeti persona: kişinin kesim öncesi Amazon alımlarını birkaç satırda özetler (İngilizce).
Girdi: kisi (kullanılmaz), gecmis (o kişinin alımları; sütunlar kategori, tarih, fiyat, varsa adet).
Çıktı: kaç alım, hangi aralıkta, ayda kaç, toplam harcama, en çok alınan kategoriler ve son alımlar."""

EN_COK = 8  # kaç kategori sayılır
SON = 5     # kaç son alım yazılır


def yaz(kisi, gecmis) -> str:
    if len(gecmis) == 0:
        return "Amazon purchase history: no purchases on record."
    g = gecmis.sort_values("tarih")
    ilk, son = g["tarih"].iloc[0], g["tarih"].iloc[-1]
    ay = max((son - ilk).days / 30.4, 1)
    harcama = (g["fiyat"] * g.get("adet", 1)).sum()
    sayim = g["kategori"].value_counts().head(EN_COK)
    son_alimlar = g.tail(SON).iloc[::-1]
    return "\n".join([
        "Amazon purchase history:",
        f"- {len(g)} purchases on {g['tarih'].dt.date.nunique()} different days from {ilk:%Y-%m-%d} to {son:%Y-%m-%d}"
        f" (about {len(g) / ay:.1f} purchases a month)",
        f"- total spend ${harcama:,.0f}, median item price ${g['fiyat'].median():.2f}",
        "- most bought categories: " + ", ".join(f"{k} ({n})" for k, n in sayim.items()),
        "- most recent purchases: " + "; ".join(
            f"{r.tarih:%Y-%m-%d} {r.kategori} ${r.fiyat:.2f}" for r in son_alimlar.itertuples()),
    ])
