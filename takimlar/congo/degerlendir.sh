#!/usr/bin/env bash
# Congo değerlendirme betiği — olcum/calistir.py tarafından internetsiz çalıştırılır.
# Tanımlı ortam değişkenleri: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI
set -euo pipefail

# auto: model/artifacts varsa TIDL (açılamazsa açık hata), yoksa CPU.
CALISTIRICI="${CONGO_CALISTIRICI:-auto}"
# TIDL başlık değeri (0x20250429) kartta doğrulanana kadar yalnızca uyarı verir.
BASLIK_DENETIMI="${CONGO_BASLIK_DENETIMI:-uyar}"

python3 "${TAKIM_DIZINI}/src/degerlendir.py" \
  --test-seti "${TEST_SETI}" \
  --model-dizini "${TAKIM_DIZINI}/model" \
  --cikti "${CIKTI_DIZINI}/sonuc.json" \
  --calistirici "${CALISTIRICI}" \
  --baslik-denetimi "${BASLIK_DENETIMI}"
