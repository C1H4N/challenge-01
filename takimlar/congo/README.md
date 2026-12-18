# İZ — Her yüzey bir kontrol paneli

Sıradan bir masayı, altına tek kablo ya da tek tuş eklemeden dokunmatik bir kontrol paneline dönüştüren sistem: T3-GEM-O1'in
kendi titreşim sensörü (ICM-20948 ivmeölçer + jiroskop) vuruşun **hangi bölgeye** yapıldığını tek noktadan öğrenir ve kararı
internetsiz, kartın üzerinde verir.

> **Taslak (18 Aralık 2026).** Sonuçlar bugüne kadarki tek kişilik, tek oturumluk veriye aittir. Çok kişili veri, ayrı oturumdan
> son test seti ve demo videosu 18–20 Aralık'ta eklenecek; bu bölümler o zaman güncellenecek.

## Problem ve kullanım senaryosu

Dokunmatik ekranlar eldivenle ve ıslak elle çalışmaz, tuşlar kirlenir ve bozulur, çok tuşlu bir panel her tuş için ayrı sensör
ve kablo ister. İZ'de yüzeyin kendisi arayüzdür: kart masanın üzerine (ya da altına) bantlanır, masadaki bölgeler komutlara
bağlanır. Fabrika ve laboratuvar panelleri (eldivenli kullanım), erişilebilirlik (kabartmalı işaretli büyük yüzey), mevcut
mobilyaların akıllı hâle getirilmesi gibi kullanımlar hedeflenir.

**Neden yapay zekâ?** Birden fazla sensörle vuruşun yeri, titreşimin sensörlere varış zamanlarının farkından basit bir hesapla
bulunur. Tek sensörle böyle bir kapalı çözüm yoktur; konum ancak titreşimin biçiminden (sönüm, eksenler arası dağılım,
jiroskobun dönme bileşeni) öğrenilebilir.

**Neden kartta (uçta)?** Bir tuşun 100 ms içinde tepki vermesi gerekir; buluta gidip gelmek bu döngüye girmez. Sistem kurulumdan
sonra internetsiz çalışır, kamera kullanmadığı için kimseyi görüntülemez ve düşük güçle çalışır.

## Donanım düzeneği

- **Kart:** T3-GEM-O1 (TI AM67A), T3 Gemstone OS Minimal v2026.1 + t3-gem-o1-edgeai 11.0.
- **Sensör:** Kartın üzerindeki ICM-20948 (SPI, `/dev/spidev0.3`); ivme ±8 g, jiroskop ±1000 °/sn, nominal 1125 Hz (kartta
  ölçülen ≈1136 Hz), FIFO ile okunur. Harici sensör, kamera ya da mikrofon yoktur.
- **Düzenek:** Kart masaya bantlanır; dört bölge (sol-üst, sağ-üst, sol-alt, sağ-alt) kartın dört yanında, karta 2–3 cm
  uzaklıkta başlayan A4 kâğıt karelerdir. Kartın bölgelerin **ortasında** olması önemlidir: 16 Aralık deneylerinde kart köşede
  iken aynı sütundaki bölgeler karıştı (25/40), ortada iken ayrıştı (31/40, jiroskopla 35/40).

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır. Ek Python ya da sistem paketi gerekmez:
`requirements.txt` ve `apt.txt` boştur; numpy ve TIDL destekli onnxruntime referans ortamda hazır gelir.

```bash
# Kurulum: ek adım yok (requirements.txt ve apt.txt boş, model/ repoda)

# IMU öz-testi (kart masada hareketsizken)
sudo python3 takimlar/congo/src/imu_dogrula.py

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim congo
```

`degerlendir.sh`, `model/artifacts/` (TIDL derlemesi) varsa modeli TIDL ile çalıştırır ve TIDL açılamazsa açık hata verir;
yoksa CPU ile çalıştırır (`CONGO_CALISTIRICI=cpu|tidl` ile zorlanabilir). Canlı uygulama 18 Aralık'ta eklenecek.

## Model

- **Mimari:** Vuruş tepesine hizalı 144 örneklik (≈127 ms) 6 eksenli pencereden 54 özellik (ivme ve jiroskop için zaman
  bantlarındaki enerji payı ve kısa gecikmeli özilinti; vuruş şiddetinden bağımsız) → 1×1 evrişimlerle yazılmış küçük çok
  katmanlı ağ: 54 → 32 → 16 → 4 (2 356 parametre). Ağ, TIDL'in kesin desteklediği katmanlarla (Conv 1×1, ReLU) kuruldu.
- **Model biçimi:** ONNX (opset 13, şekil çıkarımı yapılmış, tek çıkış, yalnızca Conv 1×1 ve ReLU); `model/model.onnx` +
  `model/model_meta.json` (sınıf sırası, özellik ölçekleme değerleri, eğitim bilgisi) + `model/artifacts/` (TIDL derlemesi).
- **Görev türü:** 4 sınıflı sınıflandırma (vuruşun yapıldığı bölge).
- **Başarım metriği ve gerekçesi:** Makro-F1. Her bölgeye eşit ağırlık verir; bir bölgenin sürekli başka bölge sanılması
  (gerçek kullanımda yanlış tuş) doğruluğu az etkilerken Makro-F1'i belirgin düşürür. Ek olarak %95 bootstrap güven aralığı,
  doğruluk, gecikme ve vuruşu bulunamayan örnek sayısı raporlanır; vuruşu bulunamayan örnek **hata sayılır**, atlanmaz.
- **Eğitim verisi:** Takımın kendi topladığı veri. 16 Aralık 2026, tek kişi, kart dört bölgenin ortasında; bölge başına 20
  vuruş (toplam 80), hafif ve orta şiddet karışık. Kayıt, ekranda karışık sırayla hedef bölgeyi gösteren bir program ile
  yapıldı; etiket gösterilen hedeftir. Ham kayıtlar repoya konmadı (veri setini paylaşmak zorunlu değil).
- **Test verisi:** `test-seti/` — aynı oturumda, eğitim bittikten ve ara verildikten sonra alınan, eğitimde **hiç kullanılmamış**
  40 vuruş (bölge başına 10). Her örnek vuruşu içeren ham 1,4 sn'lik kayıttır (CSV, 6 eksen); değerlendirme vuruşu kendisi
  bulur. Biçim: `ornekler/*.csv` + `etiketler.csv` + `siniflar.txt`. Ayrı günden ve kart söküp takılmış bir oturumdan oluşan son
  test seti 18 Aralık'ta bununla değiştirilecek.
- **Eğitim süreci:** Bilgisayarda (`training/iz_egit.py`): PyTorch, tam veriyle 400 adım, Adam, sabit tohum; saniyeler sürer.
  Aynı doğrulama katlarında iki taban çizgisiyle karşılaştırıldı (5 katlı çapraz doğrulama, eğitim verisinde):
  ölçeklenmiş 3-NN %72,5, lojistik regresyon %75,0, İZ ağı %75,0 doğruluk.
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_06_00, 8 bit nicemleme, 20 kare temel kalibrasyon,
  `c7x_firmware_version 11_00_00_00`; `training/tidl_derle.py`. TI'ye göre derleme yalnızca x86 bilgisayarda yapılabildiği için
  Ubuntu 22.04 x86 üzerinde (GitHub Actions) yapıldı. Derlenmiş ağ dosyasının başlığı `0x20250429` (SDK 11.0) doğrulandı.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Sınıflandırıcı ağın **5 düğümünün tamamı** tek alt grafik olarak C7x/MMA'da
  (TIDL) çalışır, CPU'ya düşen katman yoktur. Vuruş tespiti ve 54 özelliğin çıkarımı CPU'da (numpy, ≈4 ms) yapılır.
- **Hazır model kullanıldıysa:** Kullanılmadı; model sıfırdan eğitildi.

## Sonuçlar

`olcum/calistir.py` ile gerçek T3-GEM-O1 üzerinde, `test-seti/` ile (18 Aralık 2026, sonuç `basarili`):

| | TIDL (C7x, 8 bit) | Yalnız CPU |
|---|---|---|
| Makro-F1 | **0,793** (%95 güven aralığı 0,66–0,91) | 0,793 |
| Doğruluk | %82,5 (33/40) | %82,5 |
| Model gecikmesi ortalama / p95 | 1,62 / 1,69 ms | 0,72 / 0,79 ms |
| Uçtan uca (vuruş tespiti + özellik + model) | 5,9 ms (≈169 vuruş/sn) | 5,0 ms (≈199 vuruş/sn) |
| Vuruşu bulunamayan örnek | 0 | 0 |

**TIDL ile CPU karşılaştırması:** 8 bit nicemleme doğruluğu değiştirmedi (kalibrasyon verisinin 80 örneğinin 80'inde TIDL ve CPU
aynı bölgeyi seçti; olasılıklar arasındaki en büyük fark 0,044). Bu küçük ağda (2 356 parametre) TIDL, CPU'dan yavaştır: verinin
hızlandırıcıya gidip gelmesinin sabit maliyeti, hesaplamanın kendisinden büyüktür. Her iki durumda da karar, tuş için hedeflenen
100 ms'nin çok altındadır.

Karışıklık matrisi (satır gerçek, sütun tahmin): sol-üst, sağ-üst ve sol-alt 10/10; **sağ-alt 3/10** (5 vuruş sol-alt, 2 vuruş
sol-üst sanıldı). Sınırlar: tek kişi, tek oturum, 80 eğitim vuruşu; başka kişiye ve kartın söküp takılmasına dayanıklılık henüz
ölçülmedi.

## Demo videosu

Henüz çekilmedi (20 Aralık 2026). Bağlantı buraya ve başvuru formuna eklenecek.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

- **Claude (Anthropic):** kod (IMU sürücüsü, İZ hattı, eğitim ve değerlendirme betikleri, testler), deney analizi, belgeler.
- **Gemini (Google):** ilk değerlendirme/TIDL hattı taslağı (sonradan İZ'e uyarlandı) ve TIDL derleme rehberi.

## Takım ve lisans

- **Takım:** Congo
- **Takım Kaptanı:** [@C1H4N](https://github.com/C1H4N)
- **Üyeler:** [@C1H4N](https://github.com/C1H4N), [@yedemirci](https://github.com/yedemirci), [@Tizhqy](https://github.com/Tizhqy)
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf kütüphaneler:** numpy (BSD-3-Clause), ONNX Runtime ve TI'nin TIDL destekli sürümü (referans ortamda),
  eğitimde PyTorch (BSD-3-Clause), scikit-learn (BSD-3-Clause), ONNX (Apache-2.0); derlemede TI edgeai-tidl-tools 11_00_06_00
  (TI'nin lisans koşulları). Hazır model ya da dış veri seti kullanılmadı.
