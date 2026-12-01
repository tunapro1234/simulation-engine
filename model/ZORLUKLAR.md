# model katmanı: zorluklar

Biçim: ne denendi, neden olmadı, bir şirket bunu yaparken neye ihtiyaç duyardı.

## 1 Ara 2026

- **"Sabit tahmin" tek bir sayı değil, bir karar.** Hedefi görmeden taban oranını bulmak gerekiyor. Tüm geçmişten
  alınırsa (20 ay) oran çok yüksek çıkar, çünkü hedef dönem 12 hafta. Geçmişin son 84 gününü aldık; bu da mevsimi
  (yaz sonu → sonbahar) yok sayıyor. Şirket için: taban oranı hedef dönemle aynı uzunlukta ve mümkünse aynı mevsimden
  ölçülmeli; yoksa en basit taban bile yanlı başlar.
- **Tahminci hedef dönemin uzunluğunu bilmiyor.** `tahmin(veri, persona_yaz)` imzasında "kaç günlük dönemi tahmin
  ediyorum" bilgisi yok; şimdilik dosyada sabit (84). LLM'e soru sorarken de bu lazım olacak ("önümüzdeki 12 haftada").
  Veri sözlüğüne `kesim` ve `donem_gun` eklenmesini önerdim.
- **Hangi kişi × kategori puanlanacak?** Izgara veri tarafında belli olmalı (`kategoriler` listesi). Tahminci kendi
  seçerse en çok satan kategorileri seçmek bile geçmişe bakarak yapılan bir ayardır.
- **Dünya modelinde ilk varsayım hemen çıktı:** stok yetmeyince kim alamaz? Veride sıra yok; herkesin olasılığını
  aynı oranda küçülttük. Gerçekte erken gelen alır; şirket için sipariş saati ve stok kaydı gerekir. Amazon panel
  verisinde stok bilgisi yok, yani bu kısıt bu veriyle sınanamaz.
- **Sözleşme iş sırasında değişti** (v0 kilit/saklı klasör → v1 Gall). İki subagent oturum kapanınca yarıda kaldı,
  yeniden başlatıldı. Küçük ama gerçek: çok agentlı kurulumda arayüz dosyası tek doğruluk kaynağı olmalı.

## 1 Ara 2026, gece (gerçek veri bağlandı: Open E-Commerce, 4.521 kişi × 20 kategori)

- **LLM'e erişim tek yoldan: `claude -p` (abonelik).** API anahtarı yok, `anthropic` paketi yok. Çağrı başına 1–3 sn ve
  ~900 token; 4.521 kişi 4 paralelle kabaca bir saat. Şirket için: toplu simülasyon bir API anahtarı ve toplu (batch)
  uç ister; abonelik CLI'si pilot içindir. Kota dolunca CLI hatası "bozuk yanıt" gibi görünüyordu ve kalan herkes
  sessizce sabit tahmini alacaktı; %10'dan fazla kişi bozuksa koşu artık hata verip duruyor.
- **Boş persona ile LLM tek bir çağrıdır.** Herkesin istemi aynı, herkes aynı 20 sayıyı alır. v003 ("LLM, persona yok")
  aslında "LLM'in kategori taban oranı tahmini"dir; 3 kişilik pilotta ortalaması 0,27, gerçek oran 0,11: LLM alımı
  fazla tahmin ediyor. Demografi eklenince daha da arttı (0,33); geçmiş özeti düşürdü (0,17). 3 kişi kanıt değil, yön.
- **Anket kesimden sonra doldurulmuş (2022 sonu).** "Son 12 ay geliri", hane büyüklüğü, "ne sıklıkla sipariş verirsiniz"
  hedef dönemi de kapsar; demografi personaları bunu isteme taşır. Küçük ama gerçek bir sızıntı. Şirket için: profil
  alanlarının "ne zaman ölçüldü" damgası olmalı.
- **Beyan ile kayıt çelişiyor.** Bir kişi "ayda 5'ten az sipariş" demiş, kaydında ayda ~20 kalem var (kalem ≠ sipariş).
  LLM'e ikisi birlikte gidiyor; hangisine inanacağı belirsiz.
- **Persona yöntemlerinin yarısı bu veriyle yazılamıyor.** big5, gps, schwartz, construction, twin2k kişilik/değer/tercih
  ölçümü ister; alışveriş panelinde yok. Rastgele çekmek kişiyle ilgisiz gürültü olurdu; yazmadık (persona/YONTEMLER.md).
- **Bütçe kısıtı skoru bozabiliyor.** Bütçe vekili (geçmiş ortalama harcama) yalnız olasılığı küçültür. Sabit tahminde
  Brier'i biraz iyileştirdi (0,1003 → 0,0996) ama LightGBM'de bozdu (0,0828 → 0,0854): iyi bir tahminci bütçeyi zaten
  geçmişten öğrenmiş, üstüne kısmak çift sayım. Dünya kısıtı tahmincinin bilmediği bir şeyi eklemeli.
- **Beş kısıttan dördü bu veriyle sınanamaz.** Stok, kargo kapasitesi, iade ve fiyat tabanı için kayıt yok (iade alanı
  bile yok; hedef brüt alım). Bunlar senaryo düğmesi olarak duruyor, varsayılanı kapalı. Şirket için: stok, teslimat ve
  iade kayıtları sipariş kaydıyla aynı anahtarla tutulmalı.
- **Kesim ve dönem uzunluğu artık veriden geliyor** (`veri["kesim"]`, `veri["donem_gun"]`); ilk günkü sabit 84 kalktı.
- **LLM pilotu (100 açık kişi, ~200 çağrı, haiku-5-5):** Brier taban 0,139, demografi 0,155, geçmiş özeti 0,092;
  sabit 0,104, LightGBM 0,082. Yalnız geçmiş verilince LLM sabiti geçiyor ama LightGBM'e yetişmiyor; demografi
  ortalamayı yukarı itip (0,30, gerçek 0,12) zarar veriyor. LLM alım sıklığını fazla tahmin ediyor: kalibrasyon şart.
