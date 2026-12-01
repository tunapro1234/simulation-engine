# Doğrulama: zorluklar

- 1 Ara: Gerçek veri gelmeden hat denenemiyordu. `model/sahte.py` sahte modül olarak takılıp `kos.py` geçici klasörde koşturuldu; gerçek `surumler/` numarası harcanmadı.
- 1 Ara: Sabit tahmin 0,5'in altında kaldığı için doğruluğu "hep almadı" demekle aynı; seyrek alımda doğruluk tek başına yanıltır, Brier ve kategori payı hatasıyla birlikte okunmalı.
- 1 Ara: Kategori payı hatası mutlak değer olduğu için yeniden örneklemede yukarı kayar; aralığı kabaca okuyun.
- 1 Ara: Site mobilde yatay taştı (ızgara içinde `margin: auto` olan sayfa içeriğine göre genişledi). `site-kontrol` bunu `file://` adresinde yakalamadı, ekran görüntüsüne bakınca görüldü.
- Açık: sitede gösterilen kod sürümün commit'inden okunur; koşu commit edilmemiş kodla yapıldıysa sayfadaki kod koşan kod olmayabilir. Koşudan önce commit atın.
