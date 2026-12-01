# Veri katmanı: zorluklar

- **Open E-Commerce diskte yoktu (1 Ara 2026).** Eski kod yolu veri kökünden bekliyordu ama dosya sunucuya taşınmamış. Harvard Dataverse'ten indirildi, md5 tutuyor.
- **Gözlem süresi kişiden kişiye değişiyor.** Herkes verisini farklı gün dışa aktarmış (Kas 2022 - Mar 2023). Erken aktaran birinin Aralık alımı görünmez; "almadı" ile "verisi kesilmiş" karışır. Çözüm: son alımı pencere bitişinde ya da sonra olanları tut. 6 aylık pencerede 5.027 kişiden 2.152 kalıyordu; pencere 84 güne inince 4.521 kalıyor. Seçim yine pencereden sonra alışveriş yapmış olanlara kayıyor. Dışa aktarım tarihi veride olsaydı bu yanlılık olmazdı.
- **Kategori çok ince.** 1.871 Amazon kategorisi var (SHIRT, PANTS, SOCKS ayrı). İlk sürümde en yaygın 20'si alındı; üst kategoriye toplama yapılmadı.
- **"Olaylar" veride yok.** Anketteki hayat değişiklikleri tarihsiz. Şimdilik olaylar takvimden elle yazılan 12 satır (Prime Day, Black Friday, COVID); tarihleri önce hafızadan yazıldı; 2 Ara'da her biri kaynakla doğrulandı (kaynak sütunu). Hafızadaki bir hata çıktı: 2022-10-11 Prime Day değil, Prime Early Access Sale.
- **Kişi başına geçmiş çok dengesiz.** Ortanca 228 alım, en az 1, en çok 4.099.
- **Anket kesimden sonra dolduruldu.** Gelir, hane, sipariş sıklığı gibi alanlar 2022 sonundaki durumu söyler; kesim geriye çekildikçe (ör. 2019) sızıntı büyür. Sütun sütun işaretleme open-ecommerce/README.md'de.
- **Katmanlar aynı anda yazılınca arayüz kaydı.** İlk yukle.py anket sütunlarını Türkçe adlandırdı ve tarihi metin bıraktı; persona kodu ham Q-* adlarını, tahminciler datetime bekliyordu. Ham adlara ve datetime'a döndüm.
- **Deneme koşusu sürüm numarası yaktı.** Uçtan uca denemek için kos.py'yi çalıştırınca surumler/v001-deneme-data oluştu. Deneme için kos.py'yi değil, parçaları elle çağırmak gerekir.
