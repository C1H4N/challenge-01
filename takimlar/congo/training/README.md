# training/

Model eğitimi, ONNX dışa aktarımı, TI TIDL (AM67A / J722S) derlemesi ve `test-seti/` hazırlama betikleri.
Eğitim ve TIDL derlemesi PC'de yapılır; ham eğitim verisi repoya konmaz.

| Dosya | Görevi |
|---|---|
| `model.py` | TIDL dostu 2B spektrogram CNN (`SpektrogramCNN`, giriş `(1, 6, 64, 32)`, çıkış `logitler` + `gomme`) ve ONNX aktarıcı |
| `egit.py` | Oturum bazlı eğitim (sızıntısız), `model.onnx`, `model_meta.json`, `anomali_kalibrasyon.json` ve `kalibrasyon.npy` üretir (`--sahte` ile veri beklemeden boru hattı sınanabilir) |
| `tidl_derle.py` | `edgeai-tidl-tools 11_00_06_00` (`c7x_firmware_version=11_00_00_00`) ile ONNX → TIDL `artifacts/` derler ve `0x20250429` başlığını doğrular |
| `test_seti_hazirla.py` | Ayrı test oturumlarındaki ham IMU kayıtlarından `olcum/kontrol.py` uyumlu `test-seti/` (`ornekler/`, `etiketler.csv`, `siniflar.txt`) oluşturur |
