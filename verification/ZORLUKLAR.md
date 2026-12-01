# Doğrulama: zorluklar

- 1 Ara: Gerçek veri gelmeden hat denenemiyordu. `model/sahte.py` sahte modül olarak takılıp `kos.py` geçici klasörde koşturuldu; gerçek `surumler/` numarası harcanmadı.
- 1 Ara: Sabit tahmin 0,5'in altında kaldığı için doğruluğu "hep almadı" demekle aynı; seyrek alımda doğruluk tek başına yanıltır, Brier ve kategori payı hatasıyla birlikte okunmalı.
- 1 Ara: Kategori payı hatası mutlak değer olduğu için yeniden örneklemede yukarı kayar; aralığı kabaca okuyun.
- 1 Ara: Site mobilde yatay taştı (ızgara içinde `margin: auto` olan sayfa içeriğine göre genişledi). `site-kontrol` bunu `file://` adresinde yakalamadı, ekran görüntüsüne bakınca görüldü.
- Açık: sitede gösterilen kod sürümün commit'inden okunur; koşu commit edilmemiş kodla yapıldıysa sayfadaki kod koşan kod olmayabilir. Koşudan önce commit atın.
- 1 Ara gece: Sözleşme iş sırasında iki kez değişti (sürüm numarası → tarih adlı deney, tek sayfa → sekmeli site). Eski iki kayıt `surumler/`den `deneyler/`e taşındı; sabit tahmin açık/test bölmesiyle yeniden koşuldu, sonuç değişmedi (Brier 0,100).
- 1 Ara gece: `site/uret.py` sekmeler ve beş grafik gelince ~130 satıra çıktı; HTML parçaları `site/parca.py`ye, Markdown çevirici `site/md.py`ye ayrıldı (bağımlılık eklememek için kendi küçük çeviricimiz).
