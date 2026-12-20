# İZ — Her yüzey bir kontrol paneli

## Problem ve kullanım senaryosu

İZ, masaya vurulan yeri T3 Gemstone O1 üzerindeki tek bir hareket sensörüyle belirler. Dört bölge, tarayıcıda dört sanal anahtarı kontrol eder. Kamera ve mikrofon model girdisi olarak kullanılmaz. Kart vuruşu algılar, bölgeyi seçer ve komut kararını verir. Bilgisayar yalnızca paneli gösterir.

| Masanın bölgesi | Sol | Sağ |
|---|---|---|
| Üst | Işık | Müzik |
| Alt | Fan | Kapı |

Amaç, örneğin eldivenle çalışılan bir tezgâha her tuş için ayrı sensör ve kablo takmadan dokunarak komut verebilmektir. Aynı noktadan ölçülen titreşimin sönümü ve eksenlere dağılımı, vuruş konumuna göre değişir. İZ bu ilişkileri kalibrasyon örneklerinden öğrenir. Kurulumdan sonra internet bağlantısına ihtiyaç duymaz.

## Donanım düzeneği

Kart dört işaretin merkezindedir. USB bağlantısı güç ve panel erişimi sağlar. Her bölgedeki darbeler aynı kart üzerindeki ICM-20948 sensörüyle ölçülür. Modelin girdisi yalnızca bu sensörün altı eksenidir.

## Kurulum ve çalıştırma

Referans ortam T3-GEM-O1 (TI AM67A / J722S), T3 Gemstone OS Minimal v2026.1, Ubuntu 22.04 ve t3-gem-o1-edgeai 11.0'dır. NumPy ve TIDL destekli ONNX Runtime kartta hazırdır. Ek paket veya model indirmesi gerekmez. Aşağıdaki komutları depo kökünde çalıştırın.

```bash
python3 olcum/kontrol.py --takim congo
sudo python3 olcum/calistir.py --takim congo
```

`degerlendir.sh`, [80 kayıtlık test setini](test-seti/README.md) kullanır. Paketle gelen TIDL dosyaları bulunduğunda hızlandırıcı açılamazsa hata verir. Sonuçta `ornek_sayisi` 80, `ek_metrikler.tidl_aktif` 1 olmalıdır. Bu ölçüm için masaya vurmak gerekmez.

### Canlı uygulama

1. Kartı dört işaretin ortasına yerleştirin. Kablo kartı çekmemeli. Kartın yönünü, yüzeye temasını ve işaretleri kalibrasyondan sonra koruyun.
2. Bilgisayardan `ssh -L 8765:127.0.0.1:8765 kullanici@kart` ile bağlanın. Yer tutucuları kendi kart bilgilerinizle değiştirin.
3. Kartta depo kökünden aşağıdaki komutları çalıştırın.

```bash
cd takimlar/congo
sudo python3 src/imu_dogrula.py
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py --calistirici tidl --guven 0.70'
```

4. Bilgisayarda [paneli açın](http://127.0.0.1:8765). Canlı sensör ve TIDL ibaresini kontrol edin. Her işarete tek tek vurup aralarda yaklaşık bir saniye bekleyin. Uygulamayı Ctrl+C ile kapatın.

En yüksek sınıf skoru %70'e ulaşırsa o anahtarın durumu değişir. Daha düşük skorda panel “belirsiz” gösterir ve komut üretmez. Skor, tek vuruş için modelin güvenini gösterir. Canlı doğruluğu ölçmek için gerçek hedefler ayrıca kaydedilmelidir.

Canlı akışta tetikleme için art arda iki ivme örneğinin gürültü eşiğini geçmesi gerekir. Üst üste binen pencerelerde aynı vuruş tepesi tekrar komut üretmez. Bu iki kontrol demo çekiminden sonra kayıt oynatma testinde görülen çift tetiklemeler için eklendi. Demodaki model ve %70 komut eşiği korundu. Bu değişiklikler kayıtlı test setini puanlayan kodu etkilemez.

## Model

- **Sensör** · Kart üzerindeki ICM-20948, SPI üzerinden üç eksenli ivme (±8 g) ve üç eksenli açısal hız (±1000 °/sn) sağlar. Nominal 1125 Hz, ölçülen yaklaşık 1136 Hz.
- **CPU** · İvme tepesini bulur. Tepe öncesi 16 ve tepe dahil sonraki 128 örnekten oluşan pencereden 54 özellik çıkarır. Zaman bantlarındaki enerji payları ve kısa gecikmeli özilintiler, eğitim istatistikleriyle ölçeklenir.
- **C7x/MMA** · Sıfırdan eğitilen 54 → 32 → 16 → 4 ağının üç 1×1 evrişim ve iki ReLU düğümü tek TIDL alt grafiğinde çalışır. ONNX opset 13, 2.356 parametre, 8 bit nicemleme. Ağın tamamı hızlandırıcıya aktarılır.
- **Eğitim** · PyTorch, Adam, 400 epok, tohum 0. [Eğitim ve derleme ayrıntıları](training/README.md). [Kaynak kodu](src/README.md).

### Veri ve deney düzeni

İki farklı kişi iki farklı masada dörder işaret kullandı. Her kurulumda 120 kalibrasyon vuruşu (her bölgeden 30) ve daha sonra ayrı bir oturumda 40 test vuruşu (her bölgeden 10) kaydedildi. İşaretler karışık sırayla gösterildi. Kalibrasyondaki ön denemenin iki aşaması da eğitime dahil edildi. 80 bağımsız test kaydı eğitim, ölçekleme veya TIDL kalibrasyonunda kullanılmadı.

| Kurulum | Koşul | Eğitim | Ayrı test | TIDL doğru | CPU doğru |
|---|---|---:|---:|---:|---:|
| A · 18 Aralık 2026 | Kart aynı işaretlere tekrar bantlandı ve yeniden başlatıldı | 120 | 40 | 35 | 38 |
| B · 20 Aralık 2026 | Başka masa ve kişi, kart bantsız | 120 | 40 | 38 | 39 |
| **Toplam** | **İki kurulum için tek model** | **240** | **80** | **73** | **77** |

## Sonuçlar

T3 Gemstone O1 üzerinde `sudo python3 olcum/calistir.py --takim congo` komutuyla yapılan [internetsiz ölçüm](docs/sonuc.json) `basarili` durumuyla tamamlandı. Bilgisayardaki CPU karşılaştırması da aynı model ve aynı 80 kaydı kullanır.

Ana metrik **Makro-F1** her bölgeye eşit ağırlık verir ve hem kaçırılan hem yanlış verilen sınıf kararlarını hesaba katar. Vuruş bulunamayan kayıt hata sayılır. Bu ölçümde en yüksek skorlu sınıf seçilir. Canlı uygulamanın komut eşiği ayrıca incelenmiştir.

| Ölçüm | O1 üzerinde TIDL 8 bit | Bilgisayarda ONNX CPU |
|---|---:|---:|
| Makro-F1 | **0,91429** | 0,96280 |
| Doğruluk | %91,25 | %96,25 |
| Makro-F1 için %95 bootstrap aralığı | 0,844–0,968 | 0,909–1,000 |
| Vuruş bulunamayan kayıt | 0 | 0 |

Kartta modelin ortalama çıkarım süresi **1,64 ms**, p95 değeri **1,72 ms** oldu. Hazır kayıttan vuruş tespiti, özellik çıkarımı ve sınıflandırma toplamı ortalama **6,16 ms** sürdü. Canlı uygulamada buna sensör verisinin birikmesi (tetiklemeden sonra 200 örnek, yaklaşık 176 ms) ve panelin yenilenmesi eklenir.

### TIDL karışıklık matrisi

| Gerçek bölge ↓ / Tahmin → | Sol üst | Sağ üst | Sol alt | Sağ alt |
|---|---:|---:|---:|---:|
| Sol üst | 18 | 0 | 2 | 0 |
| Sağ üst | 0 | 18 | 1 | 1 |
| Sol alt | 0 | 1 | 19 | 0 |
| Sağ alt | 0 | 0 | 2 | 18 |

**Komut eşiği.** Kayıtlı 80 TIDL tahminine %70 eşiği uygulandığında 66 doğru komut, 14 ret ve 0 yanlış komut elde edildi. Komut üretilen kayıtların oranı %82,5'tir. Bu sayılar kayıtlı test içindir. Canlı kullanımda yanlış komut çıkabilir.

**Sınırlar.** İki kurulum da eğitimde temsil edildi. Kalibrasyon verisinde bir kurulumu tamamen dışarıda bırakan çapraz doğrulamada ağın doğruluğu %18,75 oldu. Yeni bir masada önce örnek toplamak gerekir. Kartın yerleşimi ve bant kullanımı titreşimi değiştirir. İki farklı kişi ve masa birlikte değiştiği için etkilerini ayrı ayrı ölçmedik.

## Demo videosu

[İZ — T3 Gemstone O1 üzerinde canlı masa kontrolü (YouTube)](https://youtu.be/Amrk5SP-byY)

## Bu yarışmadaki katkı

Takım bu yarışma için IMU sürücüsünü, vuruş algılayıcısını, özellik çıkarımını, sınıflandırıcıyı, veri toplama ve ölçüm hattını ve canlı paneli geliştirdi. Eğitim ve test verilerini takım topladı. Hazır model kullanılmadı.

## Kullanılan yapay zekâ araçları

Claude sürücü, eğitim, testler ve belgelerde, Gemini ilk derleme ve değerlendirme taslağında, ChatGPT / Codex birleşik modelin hazırlanmasında, ölçüm analizinde, demo dosyalarının işlenmesinde ve belgelerde kullanıldı.

## Takım ve lisans

- **Takım:** Congo
- **Takım Kaptanı:** [@C1H4N](https://github.com/C1H4N)
- **Üyeler:** [@C1H4N](https://github.com/C1H4N), [@yedemirci](https://github.com/yedemirci), [@Tizhqy](https://github.com/Tizhqy)
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf kütüphaneler:** numpy (BSD-3-Clause), ONNX Runtime ve TI'nin TIDL destekli sürümü (referans ortamda),
  eğitimde PyTorch (BSD-3-Clause), scikit-learn (BSD-3-Clause), ONNX (Apache-2.0), derlemede TI edgeai-tidl-tools 11_00_06_00
  (TI'nin lisans koşulları). Hazır model ya da dış veri seti kullanılmadı.
