# src/

Kart üzerinde çalışan kod. Çıkarımın tamamı T3-GEM-O1 üzerinde yapılır; kurulum tamamlandıktan sonra uygulama
internet bağlantısı olmadan çalışır.

## IMU altyapısı (kart üstü ICM-20948)

Kartın kendi IMU'su (ivmeölçer + jiroskop) SPI üzerinden, **yalnızca Python standart kütüphanesiyle** okunur:
pip paketi, derleme ya da apt paketi gerekmez.

| Dosya | Görevi |
|---|---|
| `imu/spi.py` | Linux spidev aktarımı (`fcntl.ioctl`, `SPI_IOC_MESSAGE`) |
| `imu/icm20948.py` | ICM-20948 sürücüsü: sıfırlama, ölçek aralıkları, örnekleme bölücüsü, DLPF, FIFO ile toplu okuma, taşma algılama |
| `imu/sahte.py` | SPI seviyesinde sahte ICM-20948: kart olmadan (PC'de) geliştirme ve test |
| `kaydet.py` | Etiketli ham kayıt: CSV (örnekler) + JSON (sınıf, oturum, koşullar, ölçülen hız, taşmalar) |
| `imu_dogrula.py` | Kartta öz-test: aygıt, WHO_AM_I, örnekleme hızı, FIFO hizası, durağanlık, baskın frekanslar |
| `spektrogram.py` | Ham 6 kanallı IMU penceresinden `(6, 64, 32)` log-genlik spektrogramı (saf numpy; eğitimle birebir aynı) |
| `metrikler.py` | Makro-F1, karışıklık matrisi, %95 bootstrap güven aralığı, bilinmeyen anomali AUROC, gecikme/FPS (saf numpy) |
| `cikarim.py` | ONNX Runtime (TIDL / CPU) çıkarım motoru, `0x20250429` başlık denetimi (kartta doğrulanana kadar yalnızca uyarı), DDR temizliği ve min-Mahalanobis anomali skoru |
| `degerlendir.py` | `degerlendir.sh` tarafından çağrılır; `test-seti/` üzerinde ölçüm yapıp `sonuc.json` ve `ayrintili_rapor.json` yazar. Sınıf sırası `model/model_meta.json`'dan alınır (zorunlu); test setindeki etiketler modele sınıf adıyla eşlenir |

### Kartta ilk adım: IMU'yu doğrulayın

Kart masada hareketsizken:

```bash
sudo python3 src/imu_dogrula.py
```

Beklenen: tüm satırlar `GEÇTİ`, `|ivme|` ortalaması ~1 g, ölçülen hız nominale yakın (bölücü 1 → ~562 Hz).
`/dev/spidev0.3` bulunamazsa çıktıdaki aygıt listesine bakıp `--aygit` ile doğru yolu verin.

Fan çalışırken baskın titreşim frekanslarını görmek için:

```bash
sudo python3 src/imu_dogrula.py --titresim --sure 10
```

### Kayıt

```bash
sudo python3 src/kaydet.py --oturum o1 --sinif normal --etiket hiz=2 --etiket montaj=a --sure 60
```

- Çıktı varsayılan olarak repo dışında, `~/congo-veri/<oturum>/` altında. Ham eğitim verisi repoya konmaz.
- `--oturum`: kayıt oturumu. **Test seti ayrı oturum(lar)da kaydedilir**; aynı oturumdan rastgele pencere
  bölmek sızıntı yaratır.
- `--etiket`: kayıt koşulları (hız kademesi, montaj noktası, ağırlık vb.); meta veriye yazılır.
- `tasma_anlari`: FIFO taşması olduysa veri kaybının olduğu örnek numaraları. Pencereler bu noktaları aşmamalı.
- Örnekleme: `--bolucu 1` → ~562 Hz (varsayılan), `--bolucu 0` → ~1125 Hz.

### Kart olmadan (PC'de)

```bash
python src/imu_dogrula.py --sahte
python src/kaydet.py --sahte --oturum deneme --sinif normal --sure 5 --cikti veri
python -m unittest discover -s testler -v
```

Sahte sensörle üretilen kayıtların meta verisinde `"sahte": true` yazar; gerçek veriyle karıştırılmaz.

### Kaynak ve lisans

Register ayarları ICM-20948 veri sayfasına (TDK InvenSense DS-000189) ve T3 Gemstone'un resmi C örneğine
([t3gemstone/examples/imu](https://github.com/t3gemstone/examples/tree/main/imu), Apache-2.0) dayanır.
Bu klasördeki Python kodu takımımızca yazılmıştır (MIT).
