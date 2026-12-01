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

Soru: bu kişi 1 Tem 2022 - 31 Ara 2022 arasında bu kategoriden en az bir şey aldı mı?

| anahtar | satır | sütunlar |
|---|---|---|
| kisiler | 2.152 | kisi, yas, cinsiyet, egitim, gelir, irk, hispanik, eyalet, hane, siklik |
| gecmis | 731.149 | kisi, tarih, kategori, baslik, fiyat, adet (hepsi 1 Tem 2022 öncesi) |
| hedef | 43.040 | kisi, kategori, aldi (2.152 kişi x 20 kategori; ortalama 0,237) |
| olaylar | 12 | tarih, olay (Prime Day, Black Friday, COVID acil durum ilanı) |

Seçimler (hepsi `yukle.py` başındaki sabitler):
- Kesim 2022-07-01, pencere 6 ay. Veri Kas 2022 - Mar 2023 arasında toplandı; sonrası yok.
- Kişi "tam gözlenen" olmalı: son alımı 2023-01-01 ya da sonrası. 5.027 kişiden 2.152'si kalır.
- 20 kategori: geçmişte en çok farklı kişinin aldığı Amazon kategorileri. En sık ABIS_BOOK (0,50), en seyrek GIFT_CARD (0,15).
- Kategorisi boş satırlar (%5) atılır.

Çalıştır: `/srv/omega/sim/.venv/bin/python -I yukle.py` (yaklaşık 6 sn).
