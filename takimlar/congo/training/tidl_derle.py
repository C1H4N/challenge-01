#!/usr/bin/env python3
"""ONNX modelini TI TIDL (AM67A / J722S, SDK 11.0) için derler ve başlığı doğrular.

Bu betik `TIDLCompilationProvider` sunan bir ortamda çalışır: PC'deki Ubuntu 22.04 / WSL2 + Docker içinde
`edgeai-tidl-tools 11_00_06_00` ya da (sağlayıcı listede görünüyorsa) kartın kendisi. İZ modeli için:
    python3 training/tidl_derle.py --model model/model.onnx --kalibrasyon training/kalibrasyon.npy \
        --cikti model/artifacts --bit 8

Örnek kullanım:
    python3 training/tidl_derle.py \
        --model cikti_model/model.onnx \
        --kalibrasyon cikti_model/kalibrasyon.npy \
        --cikti cikti_model/artifacts \
        --bit 8

Önemli sürüm uyumu (forum bulgusu, kartta doğrulanmalı):
  - edgeai-tidl-tools: 11_00_06_00 (`11_00_08_00` karttaki 11.0 firmware ile uyumsuz)
  - advanced_options:c7x_firmware_version: 11_00_00_00
  - Beklenen artifact başlığı: 0x20250429
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

TAKIM_KOKU = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TAKIM_KOKU / "src"))

from cikarim import tidl_baslik_dogrula  # noqa: E402


def derle(ayarlar: argparse.Namespace) -> int:
    if not ayarlar.model.is_file():
        raise FileNotFoundError(f"ONNX modeli bulunamadı: {ayarlar.model}")
    if not ayarlar.kalibrasyon.is_file():
        raise FileNotFoundError(f"Kalibrasyon dosyası bulunamadı: {ayarlar.kalibrasyon}")
    if not ayarlar.tidl_tools_path:
        raise SystemExit(
            "TIDL araçlarının yolu yok: --tidl-tools-path verin ya da TIDL_TOOLS_PATH ortam değişkenini "
            "ayarlayın (edgeai-tidl-tools 11_00_06_00 kurulumunda setup.sh bunu söyler)."
        )
    if not Path(ayarlar.tidl_tools_path).is_dir():
        raise SystemExit(f"TIDL araçları klasörü bulunamadı: {ayarlar.tidl_tools_path}")

    import onnxruntime as ort

    mevcut = ort.get_available_providers()
    if "TIDLCompilationProvider" not in mevcut:
        raise RuntimeError(
            f"TIDLCompilationProvider bulunamadı (mevcut: {mevcut}). "
            "Bu betiği PC'de `edgeai-tidl-tools 11_00_06_00` ortamında çalıştırın."
        )

    kalibrasyon = np.load(ayarlar.kalibrasyon).astype(np.float32)
    if kalibrasyon.ndim != 4 or len(kalibrasyon) == 0:
        raise ValueError(f"Kalibrasyon (N, C, H, W) biçiminde ve boş olmamalı, gelen: {kalibrasyon.shape}")
    kal_sayisi = min(len(kalibrasyon), ayarlar.kalibrasyon_kare)

    if ayarlar.cikti.exists():
        shutil.rmtree(ayarlar.cikti)
    ayarlar.cikti.mkdir(parents=True, exist_ok=True)

    secenekler = {
        "tidl_tools_path": ayarlar.tidl_tools_path,
        "artifacts_folder": str(ayarlar.cikti),
        "tensor_bits": ayarlar.bit,
        "accuracy_level": ayarlar.dogruluk_seviyesi,
        "advanced_options:calibration_frames": kal_sayisi,
        "advanced_options:calibration_iterations": ayarlar.kalibrasyon_tur,
        "advanced_options:c7x_firmware_version": ayarlar.firmware,
        "debug_level": ayarlar.hata_ayiklama,
    }
    if ayarlar.platform:
        secenekler["platform"] = ayarlar.platform
    if ayarlar.surum:
        secenekler["version"] = ayarlar.surum

    oturum_ayarlari = ort.SessionOptions()
    oturum = ort.InferenceSession(
        str(ayarlar.model),
        sess_options=oturum_ayarlari,
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[secenekler, {}],
    )

    girdi_adi = oturum.get_inputs()[0].name
    cikti_adlari = [c.name for c in oturum.get_outputs()]
    for i in range(kal_sayisi):
        oturum.run(cikti_adlari, {girdi_adi: kalibrasyon[i:i + 1]})

    del oturum

    ok, mesaj = tidl_baslik_dogrula(ayarlar.cikti)
    uretilen = sorted(p.name for p in ayarlar.cikti.rglob("*") if p.is_file())
    rapor = {
        "model": str(ayarlar.model),
        "bit": ayarlar.bit,
        "firmware": ayarlar.firmware,
        "kalibrasyon_kare": kal_sayisi,
        "baslik_dogrulandi": ok,
        "baslik_mesaji": mesaj,
        "uretilen_dosyalar": uretilen,
    }
    (ayarlar.cikti / "derleme_raporu.json").write_text(
        json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(rapor, ensure_ascii=False, indent=2))
    return 0 if ok else 1


def arguman_al(argv: list[str] | None = None) -> argparse.Namespace:
    a = argparse.ArgumentParser(description="ONNX → TI TIDL (AM67A/J722S) derleme betiği.")
    a.add_argument("--model", type=Path, required=True, help="Giriş ONNX modeli")
    a.add_argument("--kalibrasyon", type=Path, required=True, help="kalibrasyon.npy dosyası")
    a.add_argument("--cikti", type=Path, required=True, help="Derlenmiş artifacts/ klasörü")
    a.add_argument("--bit", type=int, choices=[8, 16], default=8, help="Nicemleme bit genişliği (8 veya 16)")
    a.add_argument("--dogruluk-seviyesi", type=int, choices=[0, 1], default=1)
    a.add_argument("--kalibrasyon-kare", type=int, default=50)
    a.add_argument("--kalibrasyon-tur", type=int, default=5)
    a.add_argument("--firmware", default="11_00_00_00", help="Karttaki C7x firmware sürümü")
    a.add_argument("--tidl-tools-path", default=os.environ.get("TIDL_TOOLS_PATH", ""),
                   help="TIDL araçları klasörü (verilmezse TIDL_TOOLS_PATH ortam değişkeninden okunur)")
    a.add_argument("--platform", default="", help="boş bırakın (TI AM67A örneklerinde yok); eski TDA4VM değeri: J7")
    a.add_argument("--surum", default="", help="boş bırakın (TI AM67A örneklerinde yok)")
    a.add_argument("--hata-ayiklama", type=int, default=1)
    return a.parse_args(argv)


if __name__ == "__main__":
    sys.exit(derle(arguman_al()))
