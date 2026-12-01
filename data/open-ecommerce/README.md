# open-ecommerce

Open E-Commerce 1.0 (Berke, Calacci, Mahari, Yabe, Larson, Pentland; 2024). 5.027 ABD'li Amazon müşterisinin kendi dışa aktardığı 2018-2022 alım geçmişi (1,85 milyon satır) ve kısa bir anket (demografi, hane, Amazon kullanım sıklığı). Lisans CC0 1.0.

Kaynak: Harvard Dataverse, doi:10.7910/DVN/YGLYDY (sürüm 1.0). Ham dosyalar `ham/` altında durur, depoya girmez.

| dosya | bayt | md5 |
|---|---|---|
| amazon-purchases.csv | 313070173 | 3549d72735b1211ab009ff0177b94bd9 |
| survey.csv | 1560714 | 8340a44a5691c3763702683155cb5cc7 |
| fields.csv | 2532 | 45dcdf6a3f4c51ab5721a0a09e8dfdfe |

İndirme: `https://dataverse.harvard.edu/api/access/datafile/<id>?format=original` (id: alımlar 7616235, anket 7616231, alanlar 7616233).

## yukle() ne verir

Soru: bu kişi 1 Tem 2022'den sonraki 84 günde (22 Eyl 2022'ye kadar) bu kategoriden en az bir şey aldı mı?

| anahtar | boyut | içerik |
|---|---|---|
| kisiler | 4.521 satır | kisi + anketin 22 ham sütunu (Q-demos-age, Q-demos-income, Q-life-changes ...) + bolum (acik 2.298 / test 2.223) |
| gecmis | 1.452.856 satır | kisi, tarih, kategori, baslik, fiyat, adet (hepsi kesimden önce) |
| hedef | 90.420 satır | kisi, kategori, aldi (4.521 kişi x 20 kategori; ortalama 0,113) |
| olaylar | 12 satır | tarih, olay, kaynak (Prime Day, Prime Early Access, Black Friday, COVID acil durum ilanı; her satır kaynaklı) |
| kategoriler | 20 | puanlanan kategoriler, alfabetik |
| kesim, donem_gun | 2022-07-01, 84 | |

Seçimler (hepsi `yukle.py` başındaki sabitler):
- Kesim 2022-07-01, pencere 84 gün (tahmincilerin kullandığı 12 hafta).
- Kişi "tam gözlenen" olmalı: son alımı pencere bitişinde ya da sonra, ilk alımı kesimden önce. 5.027 kişiden 4.521'i kalır.
- 20 kategori: geçmişte en çok farklı kişinin aldığı Amazon kategorileri.
- Kategorisi boş satırlar (%5) atılır.
- `bolum`: kişi kimliğinin md5 özetinin ilk baytı tekse `test`, çiftse `acik`. Kesim değişse de aynı kişi aynı bölümde kalır.
- `yukle(kesim="2021-07-01")` başka kesimle çağırır (şok deneyi için); kişi kümesi ve kategoriler o kesime göre yeniden seçilir.

## Anket ne zaman dolduruldu (sızıntı notu)

Anket Kas 2022 - Mar 2023 arasında, yani kesimden sonra dolduruldu. Sütunlar ikiye ayrılır:
- Zamanla değişmez sayılabilir: Q-demos-race, Q-demos-hispanic, Q-demos-gender, Q-sexual-orientation.
- Anket anında geçerli (kesimde farklı olabilir): Q-demos-age (dilim), Q-demos-education, Q-demos-income, Q-demos-state, Q-amazon-use-howmany, Q-amazon-use-hh-size, Q-amazon-use-how-oft, Q-substance-use-*, Q-personal-diabetes, Q-personal-wheelchair, veri paylaşımı görüş soruları (Q-sell-*, Q-small-biz-use, Q-census-use, Q-research-society).
- Q-life-changes 2021'deki değişiklikleri sorar: kesimden önceki dönem, ama sonradan hatırlanarak yazılmış.

## Ham tablo

`ham/amazon-purchases.csv`: kesilmemiş 1.850.717 satır. Sütunlar: Order Date, Purchase Price Per Unit, Quantity, Shipping Address State, Title, ASIN/ISBN (Product Code), Category, Survey ResponseID. `ham/survey.csv`: 5.027 kişi. Ağırlık sütunu yok. Kişinin ilk ve son sipariş tarihi: `groupby("Survey ResponseID")["Order Date"].agg(["min", "max"])`.

Çalıştır: `/srv/omega/sim/.venv/bin/python -I yukle.py` (yaklaşık 10 sn).
