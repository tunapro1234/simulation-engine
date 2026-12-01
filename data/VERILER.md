# İnsan simülasyonu makalelerinin veri setleri

LLM ile insan simülasyonu yapan, çok atıf alan makaleler ve kullandıkları veri. Sıra kabaca etki sırası (atıf sayısı ölçülmedi). Veri boyutları (soru, kişi, deney sayıları) makalelerden hafızayla yazıldı, tek tek doğrulanmadı; disk durumu ise bakılarak yazıldı. "Diskte" sütunu 2 Ara 2026 durumu; kök `/mnt/depo1/omega/research-datasets/` (kısaca `rd/`).

| makale | veri | ne içeriyor | e-ticaret hattına uyar mı | diskte |
|---|---|---|---|---|
| Argyle ve ark. 2023, *Out of One, Many* | ANES 2012-2020 (seçim anketi) | demografi + oy, parti, siyasi tutum | hayır; persona kaynağı olarak | yalnız Anthology içindeki ANES dağılım dosyaları (`rd/anthology/configs/...`); ham ANES yok |
| Santurkar ve ark. 2023, *OpinionQA* | Pew American Trends Panel, 15 dalga | 1.498 görüş sorusu, 60 demografik grubun cevap dağılımı | hayır | yok; sim-old'daki görev SubPOP kopyasını bekliyor (`subpop-opinionqa/...`), o da diskte yok |
| Durmus ve ark. 2023, *GlobalOpinionQA* | Pew Global Attitudes + World Values Survey | ülke bazında görüş dağılımları | hayır | yok |
| Park ve ark. 2024, *Generative Agent Simulations of 1,000 People* | 1.052 kişiyle 2 saatlik görüşme + GSS, BFI, ekonomik oyunlar | kişi başına görüşme dökümü ve cevaplar | dolaylı (persona) | kısmen: `rd/genagents` kodu ve GSS demografisinden kurulmuş 3.505 hazır ajan; 1.052 kişinin görüşmeleri erişim izniyle veriliyor, bizde yok |
| Toubia ve ark. 2025, *Twin-2K-500* | 2.058 ABD'li, 4 dalgada ~500 soru | demografi, kişilik, bilişsel testler, ekonomik tercihler, ürün/fiyat soruları; dalga 4 tekrar testi | kısmen: fiyat ve ürün tercihi soruları var, gerçek alım yok | var: `rd/twin2k500` (2,4 GB) ve mega çalışma `rd/twin2k500_mega` |
| Horton 2023, *Homo Silicus* | klasik deneyler (diktatör oyunu, Kahneman-Knetsch-Thaler adalet senaryoları) | yayımlanmış deney sonuçları | hayır | gerekmez (makalelerin tabloları) |
| Aher ve ark. 2023, *Turing Experiments* | Ultimatom, bahçe yolu cümleleri, Milgram, kalabalığın bilgeliği | yayımlanmış deney sonuçları | hayır | gerekmez |
| Binz ve ark. 2025, *Centaur* | Psych-101: 160 psikoloji deneyi, 60 bin katılımcı, 10 milyon seçim | deneme deneme insan seçimleri | hayır | yok (eski `centaur` denemesi Consumer-101 alt kümesini kullandı; dosya bu klasörde değil) |
| Moon ve ark. 2024, *Anthology* | Pew ATP dalga 34, 92, 99 + LLM ile yazılmış arka plan hikâyeleri | demografik soru dosyaları, hedef dağılımlar | persona yöntemi olarak | var: `rd/anthology` (kod + yapılandırma; hikâyeler yok) |
| Chan ve ark. 2024, *PersonaHub* (1 milyar persona) | sentetik persona metinleri | tek paragraflık personalar | persona yöntemi olarak | var: `rd/personahub_*` (örnek, tam ve iki türev) |
| Hewitt ve ark. 2024, *Predicting results of social science experiments* | TESS deneyleri (70 deney) | deney koşulları ve etki büyüklükleri | hayır | yok |
| Brand, Israeli, Ngwe 2023, *Using GPT for market research* | kendi anketleri (ödeme isteği, WTP) | ürün özelliği başına ödeme isteği | kısmen (fiyat duyarlılığı) | yok; sim-old'da `ertan_wtp` görevi var |
| Berke ve ark. 2024, *Open E-Commerce 1.0* | 5.027 ABD'li Amazon müşterisinin 2018-2022 alımları + anket | gerçek alımlar, demografi | **evet, ana veri** | var: `data/open-ecommerce/ham` |
| (temel anket) GSS 1972-2024 | General Social Survey | 6.000+ değişken, demografi, tutum | persona kaynağı | var: `rd/gss/gss7224_r3.dta` (575 MB) |
| (kişilik ölçeği) BFI-2 | 60 maddelik Big Five ölçeği | madde metinleri ve puanlama anahtarı | persona yöntemi (big5) | var: `rd/bfi2` |

## Ne demek

- Çok atıf alan simülasyon makalelerinin çoğu **görüş anketi** (ANES, Pew, GSS) ya da **laboratuvar deneyi** üzerine kurulu. Gerçek alım verisiyle kişi düzeyinde doğrulama yapan tek açık veri Open E-Commerce; bu yüzden ana hat onda.
- Twin-2K-500 en zengin kişi verisi (aynı kişide ~500 cevap) ve diskte duruyor; ama alım yerine anket cevabı tahmin ediliyor. İkinci veri seti adayı bu: "kişinin anket cevaplarından fiyat/ürün tercihini tahmin et".
- Persona yöntemleri (Anthology, PersonaHub, GSS ajanları, BFI-2) veri seti değil, persona kaynağı; bunlar `model/persona/` tarafında kullanılır.

## Sıradaki

1. `data/twin2k500/yukle.py`: aynı arayüzle (kisiler, gecmis = dalga 1-3 cevapları, hedef = ürün/fiyat soruları). Önce omega-main'e sorulacak: hedefin anket cevabı olması sözleşmeye uyar mı.
2. Nüfus ağırlığı: Open E-Commerce örneklemi çevrimiçi panelden geliyor; ABD nüfusuyla karşılaştırması henüz yapılmadı. Anketteki yaş, cinsiyet, gelir, eyalet ile ACS marjinallerine göre ağırlık (raking) ayrı klasörde.
