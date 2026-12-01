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
