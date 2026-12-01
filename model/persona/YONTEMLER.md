# Persona yöntemleri: hangisi bu veriyle uyuşuyor

Veri: Open E-Commerce 1.0 (Berke ve ark. 2024). Kişi başına `survey.csv` satırı (22 soru: yaş, cinsiyet, ırk, Hispanik,
eğitim, gelir, eyalet, cinsel yönelim, hane büyüklüğü, hesabı kullanan kişi sayısı, sipariş sıklığı, sigara/esrar/alkol,
diyabet, tekerlekli sandalye, 2021 hayat değişimleri, 5 veri-gizliliği görüşü) ve Amazon alımları (tarih, birim fiyat,
adet, eyalet, ürün adı, kategori). Kişilik, değer, ekonomik tercih ölçümü **yok**.

Kaynak kısaltmaları: `edsl/` = /srv/omega/edsl/personas/, `old/` = /srv/omega/sim-old/simengine/persona/methods/.

| yöntem | kaynağı | kişi hakkında ne ister | bu veride var mı | durum |
|---|---|---|---|---|
| taban | edsl/baseline, old/baseline.py | hiçbir şey | gerekmez | yazıldı (önceden) |
| demografi | old/../sim/prediction.py `profile_text` (talp73 profili) | anket cevapları | var | yazıldı: her sütun "soru: cevap" satırı |
| gecmis_ozeti | old/../sim/prediction.py `history_text` | geçmiş alımlar | var | yazıldı |
| argyle | edsl/demographic, old/demographic.py (Argyle ve ark. 2023) | demografi satırı (orada GSS) | var (kişinin kendi anketi) | yazıldı: GSS rastgele satırı yerine kişinin kendi cevapları, birinci ağız |
| anthology | edsl/anthology, old/anthology.py (Moon ve ark. 2024) | LLM'in yazdığı yaşam öyküsü, demografiyle eşleştirilir | öykü havuzu var ama alışveriş ya da kişi bağı yok | yazıldı (uyarlama): "Question/Answer" çerçevesi korunur, öykü kişinin kendi anketinden ve alımlarından kurulur |
| homo_silicus | edsl/homo_silicus, old/homo_silicus.py (Horton 2023) | sosyal tercih tipi (bencil, adil...) | tip yok; ön cümle ve tek cümlelik donatım biçimi uyuyor | yazıldı (uyarlama): ön cümle + yaş/cinsiyet/eyalet/gelir/sıklık tek cümlede |
| twin2k | edsl/twin2k, old/twin2k.py (Toubia ve ark. 2025) | aynı kişinin Twin-2K ölçek puanları ve açık uçlu cevapları | yok (başka insanlar) | veri yok: biçimi ("gerçek kişinin anket cevapları") zaten demografi |
| big5 | edsl/big5_dial_pop, old/big5.py | Beş Faktör puanları | yok | veri yok: norm dağılımından çekmek kişiyle ilgisiz gürültü olur |
| gps | edsl/gps_survey_pop, old/gps.py | sabır, risk, güven, karşılıklılık | yok | veri yok |
| value_anchor (schwartz) | edsl/schwartz_anchor_pop, old/value_anchor.py | en önemli Schwartz değeri | yok | veri yok |
| construction | edsl/construction, old/construction.py | verimlilik / bencillik / eşitsizlik kadranları | yok (oyun tercihleri) | veri yok |
| econ_dial_pop | edsl/econ_dial_pop | risk, zaman indirimi, sosyal tercih parametreleri | yok | veri yok |
| gss (GSS satırı) | DURUM.md, edsl/demographic/prepare.py | GSS 2024 cevapları | yok (başka insanlar) | veri yok: aynı biçim argyle'da kişinin kendi verisiyle |

Uyarılar:
- **Zaman sızıntısı riski:** anket 2022 sonunda, kesimden (2022-07-01, `data/open-ecommerce/yukle.py`) ve hedef
  penceresinden sonra doldurulmuş. "Son 12 ay geliri", hane büyüklüğü, sipariş sıklığı beyanı hedef dönemi de kapsar.
  2021 hayat değişimleri kesimden önce. Hangi sütunun kalacağı veri tarafının kararı; persona kodu ne gelirse yazar.
- Harcama `fiyat × adet` (adet yoksa yalnız fiyat). Ürün adı (`baslik`) kullanılmıyor; kategori adları ham haliyle (ABIS_BOOK).
- `argyle`, `homo_silicus` ham sütun adlarına (`Q-demos-age` ...) bağlı; veri tarafı adları değiştirirse sessizce kısalır.
  `demografi` ve `gecmis_ozeti` sütun adına bağlı değil (yalnız `kisi`, `kategori`, `tarih`, `fiyat`).
