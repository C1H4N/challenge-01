#!/usr/bin/env python3
"""SpektrogramCNN eğitim, ONNX dışa aktarım ve Mahalanobis anomali kalibrasyon betiği.

Gerçek kayıtlarla (oturum bazlı ayrım — aynı oturumdan rastgele pencere bölme YOKTUR):
    python3 training/egit.py \
        --egitim-oturumlari ~/congo-veri/o1 ~/congo-veri/o2 \
        --dogrulama-oturumlari ~/congo-veri/o3 \
        --cikti-dizini cikti_model

TIDL derleme hattını gerçek veri beklemeden test etmek için sahte veriyle:
    python3 training/egit.py --sahte --cikti-dizini cikti_sahte --epok 3

Çıktılar (<cikti-dizini>/):
  - model.onnx                 (sabit 1×6×64×32, logitler + gomme)
  - model_meta.json            (sınıf listesi, kanal ort/std, eğitim özeti)
  - anomali_kalibrasyon.json   (bilinen tüm sınıflara min Mahalanobis parametreleri)
  - kalibrasyon.npy            (TIDL INT8 nicemleme kalibrasyon spektrogramları)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

TAKIM_KOKU = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TAKIM_KOKU / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cikarim import MahalanobisAnomali  # noqa: E402
from metrikler import sinif_metrikleri  # noqa: E402
from model import SpektrogramCNN, onnx_aktar  # noqa: E402
from spektrogram import PENCERE_ORNEK, csv_oku, kaydi_pencerele, spektrogram_hesapla  # noqa: E402


def tohum_sabitle(tohum: int) -> None:
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(tohum)


def oturumlari_yukle(
    oturum_dizinleri: list[Path],
    kaydirma: int = 128,
    haric_siniflar: set[str] | None = None,
) -> tuple[list[np.ndarray], list[str]]:
    """`kaydet.py` çıktılarından taşma aşmayan ham pencereleri ve sınıf adlarını yükler."""
    haric = haric_siniflar or {"bilinmeyen"}
    pencereler: list[np.ndarray] = []
    sinif_etiketleri: list[str] = []

    for dizin in oturum_dizinleri:
        if not dizin.is_dir():
            raise FileNotFoundError(f"Oturum klasörü bulunamadı: {dizin}")
        for json_yolu in sorted(dizin.glob("*.json")):
            meta = json.loads(json_yolu.read_text(encoding="utf-8"))
            if meta.get("sahte"):
                raise ValueError(f"Sahte sensör kaydı gerçek eğitimde kullanılamaz: {json_yolu}")
            sinif = meta["sinif"]
            if sinif in haric:
                continue
            csv_yolu = json_yolu.with_suffix(".csv")
            if not csv_yolu.is_file():
                continue
            veri = csv_oku(csv_yolu)
            parcalar = kaydi_pencerele(
                veri,
                tasma_anlari=meta.get("tasma_anlari", []),
                pencere=PENCERE_ORNEK,
                kaydirma=kaydirma,
            )
            pencereler.extend(parcalar)
            sinif_etiketleri.extend([sinif] * len(parcalar))

    if not pencereler:
        raise ValueError("Seçilen oturumlarda kullanılabilir pencere bulunamadı")
    return pencereler, sinif_etiketleri


def sahte_veri_uret(
    siniflar: list[str],
    sinif_basina_ornek: int = 40,
    tohum: int = 42,
) -> tuple[list[np.ndarray], list[str]]:
    """TIDL derleme ve boru hattı sınaması için sentetik 6 kanallı IMU pencereleri."""
    rng = np.random.default_rng(tohum)
    t = np.arange(PENCERE_ORNEK, dtype=np.float32) / 562.5
    pencereler: list[np.ndarray] = []
    etiketler: list[str] = []

    for idx, sinif in enumerate(siniflar):
        temel_f = 18.0 + idx * 17.0
        for _ in range(sinif_basina_ornek):
            f = temel_f + rng.uniform(-2.0, 2.0)
            genlik = 0.05 + 0.08 * idx
            faz = rng.uniform(0, 2 * np.pi)
            ax = genlik * np.sin(2 * np.pi * f * t + faz) + rng.normal(0, 0.015, size=t.shape)
            ay = 0.6 * genlik * np.sin(4 * np.pi * f * t + faz) + rng.normal(0, 0.015, size=t.shape)
            az = 1.0 + 0.2 * genlik * np.cos(2 * np.pi * f * t) + rng.normal(0, 0.015, size=t.shape)
            gx = 3.0 * genlik * np.sin(2 * np.pi * f * t) + rng.normal(0, 0.1, size=t.shape)
            gy = rng.normal(0, 0.1, size=t.shape)
            gz = 2.0 * genlik * np.cos(2 * np.pi * f * t) + rng.normal(0, 0.1, size=t.shape)
            pencere = np.stack([ax, ay, az, gx, gy, gz], axis=1).astype(np.float32)
            pencereler.append(pencere)
            etiketler.append(sinif)

    return pencereler, etiketler


def spektrogram_dizisi(
    pencereler: list[np.ndarray],
    kanal_ort: np.ndarray | None = None,
    kanal_std: np.ndarray | None = None,
) -> np.ndarray:
    return np.stack([spektrogram_hesapla(p, kanal_ort, kanal_std) for p in pencereler], axis=0)


def gomme_ve_tahmin_topla(
    model: SpektrogramCNN,
    x: np.ndarray,
    cihaz: torch.device,
    yigin: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    tahminler = []
    gommeler = []
    with torch.no_grad():
        for i in range(0, len(x), yigin):
            girdi = torch.from_numpy(x[i:i + yigin]).to(cihaz)
            logitler, gomme = model(girdi)
            tahminler.append(logitler.argmax(dim=1).cpu().numpy())
            gommeler.append(gomme.cpu().numpy())
    return np.concatenate(tahminler, axis=0), np.concatenate(gommeler, axis=0)


def egit(ayarlar: argparse.Namespace) -> Path:
    tohum_sabitle(ayarlar.tohum)
    cihaz = torch.device("cuda" if (torch.cuda.is_available() and not ayarlar.cpu) else "cpu")

    if ayarlar.sahte:
        siniflar = ["sinif_a", "sinif_b", "sinif_c", "sinif_d"]
        x_egitim_ham, y_egitim_ad = sahte_veri_uret(siniflar, sinif_basina_ornek=32, tohum=ayarlar.tohum)
        x_dog_ham, y_dog_ad = sahte_veri_uret(siniflar, sinif_basina_ornek=12, tohum=ayarlar.tohum + 1)
    else:
        if not ayarlar.egitim_oturumlari or not ayarlar.dogrulama_oturumlari:
            raise SystemExit("Gerçek eğitimde --egitim-oturumlari ve --dogrulama-oturumlari zorunludur.")
        x_egitim_ham, y_egitim_ad = oturumlari_yukle(ayarlar.egitim_oturumlari, kaydirma=ayarlar.kaydirma)
        x_dog_ham, y_dog_ad = oturumlari_yukle(ayarlar.dogrulama_oturumlari, kaydirma=ayarlar.kaydirma)
        siniflar = sorted(set(y_egitim_ad))
        eksik = set(y_dog_ad) - set(siniflar)
        if eksik:
            raise ValueError(f"Doğrulama oturumunda eğitimde olmayan sınıf(lar) var: {sorted(eksik)}")

    ad_to_id = {ad: i for i, ad in enumerate(siniflar)}
    y_egitim = np.asarray([ad_to_id[ad] for ad in y_egitim_ad], dtype=np.int64)
    y_dog = np.asarray([ad_to_id[ad] for ad in y_dog_ad], dtype=np.int64)

    # Global kanal istatistikleri YALNIZCA eğitim setinden hesaplanır (sızıntı yok)
    x_egitim_ham_spek = spektrogram_dizisi(x_egitim_ham)
    kanal_ort = x_egitim_ham_spek.mean(axis=(0, 2, 3)).astype(np.float32)
    kanal_std = np.maximum(x_egitim_ham_spek.std(axis=(0, 2, 3)), 1e-6).astype(np.float32)

    x_egitim = (x_egitim_ham_spek - kanal_ort[None, :, None, None]) / kanal_std[None, :, None, None]
    x_dog = spektrogram_dizisi(x_dog_ham, kanal_ort, kanal_std)

    egitim_yukleyici = DataLoader(
        TensorDataset(torch.from_numpy(x_egitim), torch.from_numpy(y_egitim)),
        batch_size=ayarlar.yigin,
        shuffle=True,
    )

    model = SpektrogramCNN(sinif_sayisi=len(siniflar), gomme_boyutu=ayarlar.gomme_boyutu).to(cihaz)
    kayip_fn = nn.CrossEntropyLoss()
    iyilestirici = torch.optim.AdamW(model.parameters(), lr=ayarlar.ogrenme_orani, weight_decay=1e-4)

    en_iyi_f1 = -1.0
    en_iyi_agirliklar = None
    for epok in range(1, ayarlar.epok + 1):
        model.train()
        toplam_kayip = 0.0
        for bx, by in egitim_yukleyici:
            bx, by = bx.to(cihaz), by.to(cihaz)
            iyilestirici.zero_grad()
            logitler, _ = model(bx)
            kayip = kayip_fn(logitler, by)
            kayip.backward()
            iyilestirici.step()
            toplam_kayip += float(kayip.item()) * len(by)

        dog_tahmin, _ = gomme_ve_tahmin_topla(model, x_dog, cihaz)
        rapor = sinif_metrikleri(y_dog, dog_tahmin, len(siniflar))
        ort_kayip = toplam_kayip / len(y_egitim)
        print(f"Epok {epok:02d}/{ayarlar.epok} | kayıp {ort_kayip:.4f} | doğrulama Makro-F1 {rapor['makro_f1']:.4f}")
        if rapor["makro_f1"] >= en_iyi_f1:
            en_iyi_f1 = rapor["makro_f1"]
            en_iyi_agirliklar = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if en_iyi_agirliklar is not None:
        model.load_state_dict(en_iyi_agirliklar)

    # Mahalanobis bilinmeyen anomali kalibrasyonu (eğitim gömmeleri üzerinde)
    _, egitim_gommeleri = gomme_ve_tahmin_topla(model, x_egitim, cihaz)
    kalibrasyon = MahalanobisAnomali.uydur(
        egitim_gommeleri, y_egitim, siniflar, duzenlestirme=1e-2, esik_yuzdelik=95.0
    )

    cikti = ayarlar.cikti_dizini
    cikti.mkdir(parents=True, exist_ok=True)
    onnx_yolu = onnx_aktar(model, cikti / "model.onnx", opset=ayarlar.opset)
    (cikti / "anomali_kalibrasyon.json").write_text(
        json.dumps(kalibrasyon, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # TIDL INT8 kalibrasyonu için temsili alt küme (en çok 100 örnek, tüm sınıflardan dengeli)
    rng = np.random.default_rng(ayarlar.tohum)
    kal_indeksler = []
    sinif_basi = max(1, 100 // len(siniflar))
    for cid in range(len(siniflar)):
        aday = np.where(y_egitim == cid)[0]
        sec = rng.choice(aday, size=min(len(aday), sinif_basi), replace=False)
        kal_indeksler.extend(sec.tolist())
    np.save(cikti / "kalibrasyon.npy", x_egitim[kal_indeksler].astype(np.float32))

    meta = {
        "mimari": "SpektrogramCNN",
        "sahte_veri": bool(ayarlar.sahte),
        "siniflar": siniflar,
        "giris_sekli": [1, 6, 64, 32],
        "gomme_boyutu": ayarlar.gomme_boyutu,
        "kanal_ort": [round(float(v), 6) for v in kanal_ort],
        "kanal_std": [round(float(v), 6) for v in kanal_std],
        "dogrulama_makro_f1": round(en_iyi_f1, 6),
        "egitim_ornek_sayisi": int(len(y_egitim)),
        "dogrulama_ornek_sayisi": int(len(y_dog)),
        "tohum": ayarlar.tohum,
        "opset": ayarlar.opset,
    }
    (cikti / "model_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Tamamlandı: {onnx_yolu} (doğrulama Makro-F1={en_iyi_f1:.4f})")
    return onnx_yolu


def arguman_al(argv: list[str] | None = None) -> argparse.Namespace:
    a = argparse.ArgumentParser(description="SpektrogramCNN eğitim ve ONNX dışa aktarım betiği.")
    a.add_argument("--egitim-oturumlari", type=Path, nargs="*", default=[], help="Eğitim kayıt klasörleri")
    a.add_argument("--dogrulama-oturumlari", type=Path, nargs="*", default=[], help="Ayrı doğrulama kayıt klasörleri")
    a.add_argument("--cikti-dizini", type=Path, required=True, help="ONNX ve meta dosyalarının yazılacağı klasör")
    a.add_argument("--sahte", action="store_true", help="TIDL derleme provası için sentetik veriyle eğit")
    a.add_argument("--epok", type=int, default=25)
    a.add_argument("--yigin", type=int, default=32)
    a.add_argument("--kaydirma", type=int, default=128, help="Pencere kaydırma adımı (örnek)")
    a.add_argument("--ogrenme-orani", type=float, default=1e-3)
    a.add_argument("--gomme-boyutu", type=int, default=128)
    a.add_argument("--opset", type=int, default=13)
    a.add_argument("--tohum", type=int, default=42)
    a.add_argument("--cpu", action="store_true", help="GPU olsa bile CPU'da eğit")
    return a.parse_args(argv)


if __name__ == "__main__":
    egit(arguman_al())
