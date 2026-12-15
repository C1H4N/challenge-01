#!/usr/bin/env bash
# Congo değerlendirme betiği — olcum/calistir.py tarafından internetsiz çalıştırılır.
# Tanımlı ortam değişkenleri: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI
set -euo pipefail

CALISTIRICI="${CONGO_CALISTIRICI:-tidl}"

python3 "${TAKIM_DIZINI}/src/degerlendir.py" \
  --test-seti "${TEST_SETI}" \
  --model-dizini "${TAKIM_DIZINI}/model" \
  --cikti "${CIKTI_DIZINI}/sonuc.json" \
  --calistirici "${CALISTIRICI}"
