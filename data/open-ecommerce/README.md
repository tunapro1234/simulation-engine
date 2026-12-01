# Open E-Commerce 1.0

5.027 ABD'li Amazon müşterisi, 2018-2022 arasındaki alımlarını kendi hesaplarından indirip araştırmacılara verdi; yanında kısa bir anket doldurdu (Berke ve ark. 2024, Harvard Dataverse, açık lisans CC0).

## Soru

Bir kişi, 1 Temmuz 2022'den sonraki 12 haftada (22 Eylül'e kadar) şu 20 kategorinin her birinden alışveriş yaptı mı? Model yalnız 1 Temmuz öncesini görür.

## Sayılar

| | |
|---|---|
| kişi | 4.521 (yarısı `acik`: ayar ve eğitim; yarısı `test`: puan) |
| geçmiş | 1,45 milyon alım, Ocak 2018 - Haziran 2022 |
| soru | 4.521 kişi × 20 kategori = 90.420 evet/hayır |
| evet oranı | %11 |
| kategori | en yaygın 20: kitap, tişört, kablo, telefon kılıfı, gıda takviyesi, pantolon, ayakkabı ... |

## Neler var

- **Alım:** tarih, ürün adı, kategori, birim fiyat, adet, teslimat eyaleti.
- **Anket:** yaş dilimi, cinsiyet, ırk, eğitim, hane geliri, eyalet, hane büyüklüğü, hesabı kaç kişi kullanıyor, Amazon sıklığı, sigara/alkol/esrar, diyabet, tekerlekli sandalye, 2021'deki hayat değişiklikleri.
- **Takvim:** Prime Day, Black Friday, COVID acil durum ilanı (12 tarih, her biri kaynaklı).

## Neler yok

- İade, sepete ekleyip almama, gezinme, arama: yalnız tamamlanmış alımlar var.
- Fiyatın o günkü piyasa fiyatı, indirim, stok.
- Hesabı birden çok kişi kullanıyorsa alımı kimin yaptığı.
- Kişinin verisini hangi gün indirdiği.

## Dikkat

- **Anket kesimden sonra dolduruldu** (Kasım 2022 - Mart 2023). Gelir, eyalet, hane büyüklüğü, Amazon sıklığı gibi cevaplar 2022 sonunu anlatır, Temmuz'u değil. Değişmez sayılabilenler: ırk, Hispanik köken, cinsiyet, cinsel yönelim.
- **Kişi seçimi:** yalnız 22 Eylül 2022'den sonra da alımı görünen kişiler alındı; yoksa "almadı" ile "verisini erken indirdi" ayırt edilemez. Bu yüzden örnek, alışverişi süren kişilere kayık.
- **Örneklem:** çevrimiçi panelden; genç ağırlıklı (%60'ı 25-44 yaş, %3'ü 65+). ABD nüfusuna göre ağırlık henüz yok.

---

## Teknik

`yukle(kesim=None)` sözlük döndürür: `kisiler` (kisi, anketin 22 ham `Q-*` sütunu, bolum), `gecmis` (kisi, tarih, kategori, baslik, fiyat, adet), `hedef` (kisi, kategori, aldi), `olaylar` (tarih, olay, kaynak), `kategoriler`, `kesim`, `donem_gun`. Seçimler `yukle.py` başındaki sabitlerde. `bolum`: kişi kimliğinin md5 özetinin ilk baytı tekse test; kesim değişse de aynı kalır. Kategorisi boş alımlar (%5) atılır.

Ham dosyalar `ham/` altında, depoya girmez. İndirme `https://dataverse.harvard.edu/api/access/datafile/<id>?format=original` (alımlar 7616235, md5 3549d72735b1211ab009ff0177b94bd9; anket 7616231, md5 8340a44a5691c3763702683155cb5cc7; alan açıklamaları 7616233). doi:10.7910/DVN/YGLYDY.
