"""Anthology tarzı persona: kişinin kendi ağzından, mülakat sorusuna verilmiş cevap biçiminde bir anlatı (Moon ve ark. 2024).
Girdi: kisi (anket satırı; cümleleri argyle yöntemi kurar), gecmis (o kişinin alımları). Çıktı: "Question: ... Answer: ..."
metni. Makaledeki hikayeler LLM yazımı ve kişiye bağlı değil; burada hikaye kişinin gerçek verisinden kurulur, LLM yok."""
from model.persona.argyle.persona import cumleler

SORU = "Tell me about yourself and how you shop on Amazon."
SON = ("You are the person who gave this answer. In everything that follows, stay in character and decide exactly as "
       "this person would.")


def alisveris(gecmis) -> list:
    if len(gecmis) == 0:
        return ["I have not bought anything on Amazon so far."]
    ay = max((gecmis["tarih"].max() - gecmis["tarih"].min()).days / 30.4, 1)
    en_cok = gecmis["kategori"].value_counts().head(3).index
    son = gecmis.dropna(subset=["kategori"]).sort_values("tarih").tail(3)["kategori"].iloc[::-1]
    return [f"Over {ay:.0f} months I bought {len(gecmis)} items on Amazon, about {len(gecmis) / ay:.1f} a month,"
            f" and spent around ${(gecmis['fiyat'] * gecmis.get('adet', 1)).sum():,.0f}.",
            f"What I buy most is {', '.join(en_cok)}.",
            f"Most recently I ordered {', '.join(dict.fromkeys(son))}."]


def yaz(kisi, gecmis) -> str:
    return f"Question: {SORU}\n\nAnswer: {' '.join(cumleler(kisi) + alisveris(gecmis))}\n\n{SON}"
