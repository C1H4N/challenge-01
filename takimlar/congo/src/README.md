# Congo · İZ kaynak kodu

İZ, masaya yapılan vuruşun hangi bölgeye yapıldığını T3-GEM-O1'in kendi IMU'su (ICM-20948, ivme + jiroskop) ile bulur.
Çıkarım tamamen kartta, kurulumdan sonra internetsiz çalışır. Bu klasördeki kod kartta yalnızca Python 3.10, numpy ve
referans ortamdaki `onnxruntime` (TIDL) ile çalışır; ek paket gerekmez.

| Dosya | Görevi |
|---|---|
| `imu/` | ICM-20948 için saf Python SPI sürücüsü (`/dev/spidev0.3`), FIFO okuma, sahte sensör (kartsız test) |
| `iz/vurus.py` | Ham kayıtta vuruş tepesini bulur, tepeye hizalı 144 örneklik (≈127 ms) pencereyi keser; vuruş yoksa `VurusYok` |
| `iz/ozellik.py` | Pencereden 54 özellik: ivme ve jiroskop için zaman bantlarındaki enerji payı ve kısa gecikmeli özilinti (vuruş şiddetinden bağımsız) |
| `iz/girdi.py` | Özellikleri eğitimdeki ortalama/sapmayla ölçekler → `(1, 54, 1, 1)` model girdisi; `model_meta.json` doğrulaması |
| `cikarim.py` | ONNX Runtime motoru: TIDL (`TIDLExecutionProvider`, açılamazsa açık hata) ya da CPU; TIDL başlık denetimi |
| `degerlendir.py` | `test-seti/` → vuruş tespiti + model → `sonuc.json` (Makro-F1, güven aralığı, gecikme); vuruşu bulunamayan örnek hata sayılır |
| `metrikler.py` | Makro-F1, karışıklık matrisi, bootstrap %95 güven aralığı, AUROC, gecikme özeti |
| `kaydet.py`, `imu_dogrula.py` | Etiketli ham kayıt ve kartta IMU öz-testi |

Eğitim (`../training/`, bilgisayarda): `iz_egit.py` kartta kaydedilen oturumlardan modeli eğitir ve ONNX'e aktarır;
`iz_test_seti.py` eğitimde kullanılmamış bir oturumdan `test-seti/` yazar; `tidl_derle.py` modeli TIDL'e derler.

Testler: `python3 -m unittest discover -s testler` (eğitim gerektiren uçtan uca test, PyTorch/scikit-learn/onnx yoksa atlanır).
