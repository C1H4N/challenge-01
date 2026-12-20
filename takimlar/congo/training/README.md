# İZ eğitim ve derleme

Hazır modeli kartta çalıştırmak için yeniden eğitim gerekmez. Bu klasördeki betikler bilgisayarda çalışır. Eğitim kayıtları yayımlanmaz. Yeni kurulumlar için takımın kullandığı JSONL biçimi `iz_veri.py` içinde tanımlıdır.

Her kurulumda önce kalibrasyon oturumu, sonra ayrı bir test oturumu toplayın. Kalibrasyon oturumundaki `eğitim` ve `test` alanları ilk prototipin iç bölmesidir. Son eğitim bu iki aşamayı birleştirir. Bağımsız test dosyaları hiçbir zaman `iz_egit.py` girdisi olmamalıdır.

Takım klasöründe örnek komutlar (Python, NumPy, PyTorch, scikit-learn, ONNX ve ONNX Runtime gerekir) aşağıdadır. Çıktılar teslim modelinden ayrı tutulur.

```bash
python3 training/iz_egit.py --oturum kalibrasyon-a.jsonl kalibrasyon-b.jsonl \
  --cikti training/cikti/model --kalibrasyon training/cikti/tum.npy --tohum 0 --epok 400
python3 training/iz_test_seti.py --oturum test-a.jsonl test-b.jsonl --cikti training/cikti/test-seti
```

`iz_egit.py` her oturumu sırayla dışarıda bırakarak 3-NN, lojistik regresyon ve İZ ağını karşılaştırır. Ardından 240 örneği kullanarak son ağı eğitir. Model ve ölçekleme bilgileri birlikte kullanılmalıdır.

## TIDL

Teslimdeki `kalibrasyon.npy` sadece bu modelin 24 ölçeklenmiş eğitim girdisini içerir. Her kurulumdan her sınıf için üç örnek seçilmiştir. Tam eğitim matrisindeki sıfır tabanlı satırlar sırasıyla `77,66,89,4,6,5,72,58,106,82,62,68,208,200,148,220,185,123,147,218,128,154,179,137`. Yeni veride aynı dengeyi yeni kayıtlardan sağlayın.

Ubuntu 22.04 x86 üzerinde TI edgeai-tidl-tools 11_00_06_00 ortamında, teslim modelinin yeniden derlenmesi için aşağıdaki komut kullanılabilir.

```bash
python3 training/tidl_derle.py --model model/model.onnx --kalibrasyon training/kalibrasyon.npy \
  --cikti training/cikti/artifacts --bit 8 --dogruluk-seviyesi 0 --kalibrasyon-kare 24 \
  --kalibrasyon-tur 1 --firmware 11_00_00_00
```

SDK 11.0 için ağ başlığı `0x20250429` olmalıdır. TIDL metin dosyalarının satır sonlarını değiştirmeyin.
