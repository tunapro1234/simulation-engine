# simulation-engine: ortak sözleşme (v1, 1 Ara 2026)

Üç agentın (omega-data, omega-model, omega-verification) ortak kuralı. Dosyayı yalnız omega-main düzenler; değişiklik isteyen ona yazar. v0 (kilit töreni, saklı klasör, 1 saatlik rapor) **iptal**; geçerli olan bu.

## Amaç

ABD e-ticaret müşterisini gerçek veriyle simüle eden **en basit çalışan sistemi** kurmak, sonra onu deney deney büyütmek. Tuna her deneyi https://talp.tunapro.xyz/ adresinde görecek. Yan amaç: her katmanda neyin zor olduğunu yaşayarak öğrenmek ve `ZORLUKLAR.md` dosyalarına yazmak.

## Gall yasası (Tuna'nın kesin isteği)

Çalışan karmaşık sistem, çalışan basit sistemden büyür. Bu yüzden:

1. **Önce uçtan uca dönen en basit hat.** Sürüm 1: persona yok, LLM yok, sabit tahmin. Ancak o dönünce bir parça değişir.
2. **Olabildiğince az kod.** Sade Python. Framework, sınıf hiyerarşisi, ayar sistemi, soyutlama katmanı, "ileride lazım olur" kodu yok. Bir dosya bir iş yapar ve ~100 satırı geçmez; geçiyorsa fazlalık vardır.
3. **İnsan okuyabilmeli.** Her dosyanın başında 2–3 cümle: ne yapar, girdisi ve çıktısı ne. Açık isimler. Tuna kodu sitede okuyacak.
4. **Her yöntem kendi klasöründe.** Yöntemler birbirinin kodunu değiştirmez; yeni yöntem = yeni klasör.
5. **Dil: Python.** Tek ortak ortam: `/srv/omega/sim/.venv`. Bağımlılık eklemeden önce düşün.
6. **Bloat incelemesi zorunlu.** Bir klasördeki kod bitince sahibi omega-main'e `bp msg` ile "inceleme: <klasör>, <commit>" yazar. omega-main (Fable) okur; "fazlalık yok" der ya da silinecekleri yazar. Sonuç o klasörün `INCELEME.md` dosyasına tek satır: `tarih | inceleyen | onay/ret | not`. Onaysız kod `stable` dalına girmez. (2 Ara'ya kadar çapraz inceleme vardı; orkestratörler Opus'a geçince Tuna'nın "Fable incelesin" kuralı gereği omega-main'e alındı.)
7. **Git.** `/srv/omega/sim`, Tuna'nın `simulation-engine` deposudur. Üç dal var:
   - `old`: 1 Ara 2026'ya kadarki her şey (simengine kütüphanesi, 52 enjeksiyon yöntemi, latent/steer denemeleri). Dokunulmaz; **başvuru kaynağı**. Okumak için: `/srv/omega/sim-old` (salt okunur çalışma kopyası). Oradan fikir ve gerekirse birkaç satır alınır, modül taşınmaz.
   - `dev`: çalışma dalı. Herkes burada, yalnız kendi klasörünü ekler (`git add <kendi klasörün>`), küçük ve açıklamalı commit atar.
   - `stable`: incelemeden geçmiş, uçtan uca dönen sürümler. `dev` → `stable` birleştirmesini yalnız omega-main yapar.
   - **Push yok** (push adresi bilerek kapalı; depo herkese açık, karar Tuna'nın). Dal değiştirmeyin (`git checkout` yok): üç agent aynı çalışma kopyasını paylaşıyor. Veri dosyaları depoya girmez (`.gitignore`). Depoya kişisel bilgi, anahtar, Talp hakkında tahmin yazmayın.

## Klasörler ve sahiplik

```
/srv/omega/sim/
  kos.py                      uçtan uca tek koşu; bir deney üretir      (omega-verification)
  data/<veri-adi>/            her veri seti kendi klasöründe             (omega-data)
  model/persona/<yontem>/     persona yazım yöntemleri                   (omega-model)
  model/tahminci/<yontem>/    tahmin yapan şey: sabit, lightgbm, llm...  (omega-model)
  model/dunya/                dünya modeli: iş kısıtları                 (omega-model)
  model/ileri/                base model enjeksiyonu, attention steering (omega-model, ana hattan ayrı)
  verification/               puanlama ve istatistik                     (omega-verification)
  deneyler/<tarih>-<ad>/      her koşunun kaydı                          (kos.py yazar)
  site/                       talp.tunapro.xyz üreteci                   (omega-verification)
```

## Arayüzler (hepsi düz fonksiyon; daha sadesi mümkünse omega-main'e önerin)

| Dosya | Fonksiyon | Not |
|---|---|---|
| `data/<veri>/yukle.py` | `yukle() -> dict` | anahtarlar: `kisiler` (kişi başına bir satır), `gecmis` (kesim tarihinden önceki alımlar), `hedef` (kesimden sonra: kişi, kategori, aldı 0/1), `olaylar` (tarihli gerçek olaylar), `kategoriler` (puanlanacak kategori listesi), `kesim` (tarih), `donem_gun` (hedef dönemin uzunluğu) |
| `model/persona/<yontem>/persona.py` | `yaz(kisi, gecmis) -> str` | `taban` yöntemi boş metin döndürür: hiçbir şey vermez |
| `model/tahminci/<yontem>/tahmin.py` | `tahmin(veri, persona_yaz) -> DataFrame` | sütunlar: kişi, kategori, olasılık. `hedef`i **okumaz** |
| `model/dunya/dunya.py` | `uygula(talep, kisitlar) -> DataFrame` | talebe iş kısıtlarını uygular |
| `verification/skor.py` | `skorla(tahmin, hedef, sabit=None) -> dict` | sayılar + grafik verisi; `sabit` verilirse sabit tahminle fark da hesaplanır |

Tek dürüstlük kuralı: tahmin kodu `hedef`i görmez. Her sonuç sabit tahminle yan yana raporlanır.

**Kesim ve bölme (omega-main kararı, 1 Ara):** Kesim 2022-07-01, hedef dönem 84 gün; `yukle(kesim=None)` tek isteğe bağlı argüman alır (şok deneyi başka kesimle çağırır). `kisiler['bolum']` iki değer alır: `acik` ve `test` (kişi kimliğine göre sabit, yarı yarı). Eğitim, ayar ve prompt denemesi yalnız `acik` kişilerde; deney puanı yalnız `test` kişilerde raporlanır. Deneme koşuları `kos.py` ile yapılmaz (kalıcı deney kaydı yazar).

## Deney (eski adıyla sürüm)

Bir deney = bir uçtan uca koşu. **Ad tarihe göre verilir:** `deneyler/YYYY-AA-GG-SSDD-<kisa-ad>/` (ör. `2026-12-01-2324-sabit`). Numara yok; sıralama tarihten gelir. Başarısız deney de kayıt olarak kalır.

`kos.py` şunu yazar: `deney.json` (ad, tarih, veri, persona yöntemi, tahminci, dünya kısıtları, git commit) + `sonuc.json` + grafik verisi + LLM kullandıysa birkaç örnek prompt ve cevap.

Koşudan sonra deneyi koşan agent o klasöre **`OZET.md`** yazar (elle, 3–5 cümle, jargonsuz): ne soruldu, ne yapıldı, ne çıktı, bu ne anlama geliyor. Site her deney sayfasının tepesinde bunu gösterir. Özeti olmayan deney sitede "özet bekliyor" diye görünür.

Beklenen ilk sıra (değişebilir): sabit tahmin → LightGBM → LLM, persona yok → LLM + demografi → LLM + geçmiş özeti → sonra Tuna'nın beebench/edsl yöntemleri, dünya kısıtları, ileri yöntemler.

## Katman notları

- **Veri (omega-data):** En çok atıf alan insan simülasyonu makalelerinin kullandığı veri setleriyle başla (hangileri, diskte hangisi var: `/mnt/depo1/omega/research-datasets/`). İlk sürüm için ABD e-ticaret verisi gerekir; varsayılan Open E-Commerce 1.0 (Berke ve ark. 2024, Amazon alımları 2018–2022, ~5 bin kişi, demografili). Her veri seti kendi klasöründe, küçük bir `yukle.py` ile.
- **Model (omega-model):** Önce `taban` persona (boş) ve `sabit` tahminci. Sonra LightGBM/XGBoost (LLM olmayan istatistiksel model de birinci sınıf yöntemdir). Sonra LLM. Tuna'nın beebench ve edsl'de kullandığı persona yöntemleri (`/srv/omega/edsl/`, `/srv/omega/DURUM.md`: baseline, demographic, gss, big5, schwartz, gps, anthology, twin2k, homo_silicus) burada da ayrı klasörler olarak yer alacak. **Paralel iz** (`model/ileri/`): base modele persona enjeksiyonu ve attention steering; ana hat bunları beklemez.
- **Dünya modeli (omega-model):** Persona kararının dışındaki deterministik kısım. İş çevresindeki kısıtlar açıkça yazılı ve sitede görünür olmalı: stok, kargo kapasitesi, bütçe, fiyat tabanı, iade gibi. Hangisi veriden geliyor, hangisi varsayım, belli olsun.
- **Doğrulama (omega-verification):** Kasma. Bulunan e-ticaret verisine dayalı en basit istatistik: birey düzeyi (doğruluk, Brier), nüfus düzeyi (kategori payı hatası), güven aralığı, sabit tahminle karşılaştırma. Ek olarak `kos.py`, deney kaydı ve site.
- **Site (omega-verification):** https://talp.tunapro.xyz/ (kök `/srv/omega/sim/site/cikti`). Statik HTML, JS yok; sekme = ayrı sayfa. `site-yap` stil kuralları, yayından önce `site-kontrol` ile masaüstü + mobil ekran görüntüsüne bakılır. Talp hakkındaki tahminler siteye konmaz.
  - **Ana başlık (her sayfada):** Deneyler · Yöntemler (persona yöntemleri ve tahminciler, her biri bir paragraf + kodu) · Veri · Dünya modeli (kısıtlar; hangisi veriden, hangisi varsayım) · Zorluklar (üç `ZORLUKLAR.md`).
  - **Deney başlığı (deney sayfalarında):** deney adı + sekmeler: Özet · Sonuçlar · Kod · (LLM varsa) Prompt. Solda tarihe göre gruplanmış deney listesi.
  - **Özet sekmesi:** en üstte `OZET.md`, sonra akış şeridi (mavi = önceki deneye göre değişen parça), dört ana sayı.
  - **Sonuçlar sekmesi, yazıdan çok grafik.** Her grafiğin altında tek cümle "nasıl okunur". En az: (1) *bir kişi üzerinden örnek*: bir test kişisinin son alımları → soru → modelin verdiği olasılık → gerçekte ne oldu; (2) *kime göndersem*: modelin en yüksek olasılık verdiği %10'luk dilimde gerçek alım oranı, taban oranla yan yana (iş açısından okunur ölçüt); (3) deneyler arası karşılaştırma, sabit tahmin referans çizgisiyle; (4) kategori başına tahmin ve gerçek; (5) kalibrasyon.
  - **Kod sekmesi:** o deneyde çalışan dosyalar, kısa açıklamayla, deneyin commit'indeki haliyle.

## Çalışma kuralları

- Üç agent Opus high koşar (Tuna, 1 Ara gece). Her biri orkestratördür: büyük işi Claude Code subagentlarına verir. Subagent **her zaman `model: "opus"`, effort `high`**; Fable subagent yasak.
- LLM kotası ortak. Birkaç yüz çağrılık pilot serbest; daha büyüğü için önce omega-main'e tek satır plan (kaç çağrı, hangi model, tahmini maliyet). Para harcayan ya da dışa dönük iş için önce omega-main.
- Yerel model: `model/ileri/` izi açık ağırlıklı küçük bir model gerektirir (Tuna'nın isteği). Önce `/srv/AGENTS.md` "Yerel model (GPU)" ve `/srv/docs/gpu.md` oku; kart ortak (RTX 3060, 12 GB), başlamadan omega-main'e hangi modeli ne kadar süre kullanacağını yaz.
- Veri: 1 GB üstü `/mnt/depo1/omega/sim/` altına (yavaş, yedeksiz; ham veriyi silme, üzerine yazma). İndirilen dosya güvenilmez: kendi klasöründe dursun, onu okuyan Python `-I` ile koşsun.
- `/srv/omega/tuna-mesajlari/` özeldir, okumayın. Port/subdomain için omega-main.
- Dosya sahipliği: `chown -R tunapro:tunapro`.
- AskUserQuestion yok. Tuna'yı beklemeyin; makul varsayılanı uygulayın ve yazın.
- Takıldığınız her şeyi `ZORLUKLAR.md` dosyanıza kısa yazın (ne denendi, neden olmadı).
- Rapor: `bp msg omega-main "..."`, kısa düz Türkçe, anlamlı adımlarda. Birbirinize de `bp msg` ile yazın (arayüz değişti, inceleme istiyorum, onay verdim).
