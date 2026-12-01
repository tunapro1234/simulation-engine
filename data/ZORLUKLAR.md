# Veri katmanı: zorluklar

- **Open E-Commerce diskte yoktu (1 Ara 2026).** Eski kod yolu veri kökünden bekliyordu ama dosya sunucuya taşınmamış. Harvard Dataverse'ten indirildi, md5 tutuyor.
- **Gözlem süresi kişiden kişiye değişiyor.** Herkes verisini farklı gün dışa aktarmış (Kas 2022 - Mar 2023). Erken aktaran birinin Aralık alımı görünmez; "almadı" ile "verisi kesilmiş" karışır. Çözüm: son alımı 2023-01-01 ya da sonrası olanları tut. Bedeli: 5.027 kişiden 2.152 kalıyor ve seçim 2023 başında alışveriş yapanlara kayıyor (daha sık alıcılar). Dışa aktarım tarihi veride olsaydı bu yanlılık olmazdı.
- **Kategori çok ince.** 1.871 Amazon kategorisi var (SHIRT, PANTS, SOCKS ayrı). İlk sürümde en yaygın 20'si alındı; üst kategoriye toplama yapılmadı.
- **"Olaylar" veride yok.** Anketteki hayat değişiklikleri tarihsiz. Şimdilik olaylar takvimden elle yazılan 12 satır (Prime Day, Black Friday, COVID); tarihleri hafızadan yazıldı, kaynakla doğrulanmadı.
- **Kişi başına geçmiş çok dengesiz.** Ortanca 228 alım, en az 1, en çok 4.099.
