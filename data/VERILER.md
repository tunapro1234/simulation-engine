# İnsan simülasyonu makalelerinin verileri

LLM ile insan simülasyonu yapan, çok okunan makaleler ve hangi veriyle sınadıkları. Sayılar makalelerden hafızayla yazıldı; "bizde" sütununa diske bakılarak karar verildi (2 Aralık 2026).

| makale | veri | ne var | bizde |
|---|---|---|---|
| Argyle ve ark. 2023, *Out of One, Many* | ANES seçim anketi | demografi, oy, siyasi tutum | yok |
| Santurkar ve ark. 2023, *OpinionQA* | Pew ABD paneli | 1.498 görüş sorusu, 60 grup | yok |
| Durmus ve ark. 2023, *GlobalOpinionQA* | Pew Küresel + Dünya Değerler Araştırması | ülkelere göre görüşler | yok |
| Park ve ark. 2024, *1.000 kişinin simülasyonu* | 2 saatlik görüşmeler + GSS, kişilik, ekonomik oyunlar | kişi başına görüşme ve cevaplar | kısmen: kod ve 3.505 hazır ajan; görüşmeler izinle veriliyor |
| Toubia ve ark. 2025, *Twin-2K-500* | 2.058 ABD'li, 4 dalgada ~500 soru | kişilik, bilişsel test, ekonomik ve ürün tercihleri | **var** (2,4 GB) |
| Horton 2023, *Homo Silicus* | klasik ekonomi deneyleri | yayımlanmış sonuçlar | gerekmez |
| Aher ve ark. 2023, *Turing Experiments* | Ultimatom, Milgram, kalabalığın bilgeliği | yayımlanmış sonuçlar | gerekmez |
| Binz ve ark. 2025, *Centaur* | Psych-101: 160 psikoloji deneyi | deneme deneme seçimler | yok |
| Moon ve ark. 2024, *Anthology* | Pew paneli + LLM'in yazdığı hayat hikâyeleri | persona yöntemi | **var** (kod) |
| Chan ve ark. 2024, *PersonaHub* | 1 milyar sentetik persona | tek paragraflık kişiler | **var** (örnek + tam) |
| Hewitt ve ark. 2024, *Sosyal bilim deneylerini tahmin* | TESS deneyleri | deney etkileri | yok |
| Brand, Israeli, Ngwe 2023, *GPT ile pazar araştırması* | kendi anketleri | ödeme isteği | yok |
| **Berke ve ark. 2024, *Open E-Commerce*** | 5.027 Amazon müşterisinin alımları + anket | gerçek alımlar, demografi | **var: ana veri** |
| GSS 1972-2024 | Genel Sosyal Araştırma | demografi, tutum | **var** |
| BFI-2 | 60 maddelik Big Five ölçeği | sorular, puanlama | **var** |

## Ne demek

- Çok okunan simülasyon makalelerinin çoğu görüş anketi ya da laboratuvar deneyi kullanıyor. Gerçek alımla kişi düzeyinde sınamaya izin veren açık veri Open E-Commerce; ana hat bu yüzden onda.
- İkinci aday Twin-2K-500: aynı kişide ~500 cevap var, ama tahmin edilen şey alım değil anket cevabı.
- Anthology, PersonaHub, GSS, BFI-2 veri değil persona kaynağı; model katmanında kullanılır.

Dosyalar `/mnt/depo1/omega/research-datasets/` altında.
