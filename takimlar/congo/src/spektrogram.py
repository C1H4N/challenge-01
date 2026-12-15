"""IMU zaman serisinden 2B log-genlik spektrogramı (yalnızca numpy + standart kütüphane).

Eğitimde (PC) ve çıkarımda (T3-GEM-O1) birebir aynı kod kullanılır; böylece eğitim/çıkarım
ön işleme farkı (train/serve skew) oluşmaz.

Giriş:  (N, 6) ham IMU penceresi [ax_g, ay_g, az_g, gx_dps, gy_dps, gz_dps]
Çıkış:  (6, 64, 32) float32 log-genlik spektrogramı (6 kanal × 64 frekans × 32 zaman)

Notlar:
- Her kanalın ortalaması çıkarılır ve FFT'nin 0. (DC) bölmesi atılır: böylece kartın
  duruş açısına bağlı sabit yerçekimi bileşeni spektrogramı etkilemez.
- Pencere içi min-max ölçekleme YAPILMAZ; çünkü titreşim genliğinin kendisi (ör. kapalı/sessiz
  ile güçlü arıza farkı) ayırt edici bilgidir.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import numpy as np

KANAL_ADLARI = ("ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps")
KANAL_SAYISI = len(KANAL_ADLARI)

PENCERE_ORNEK = 512   # ~562 Hz'de ≈ 0,91 sn
N_FFT = 128           # rfft → 65 bölme; DC atılınca 64 frekans bölmesi
ADIM_ORNEK = 12       # (512 - 128) // 12 + 1 = 33 çerçeve → ilk 32 çerçeve
FREKANS_BOLMESI = N_FFT // 2
ZAMAN_CERCEVESI = 32
GIRIS_SEKLI = (KANAL_SAYISI, FREKANS_BOLMESI, ZAMAN_CERCEVESI)

_HANN = np.hanning(N_FFT).astype(np.float32)


def pencere_hazirla(veri: np.ndarray, uzunluk: int = PENCERE_ORNEK) -> np.ndarray:
    """(N, 6) dizisinin kanal ortalamalarını çıkarıp tam `uzunluk` satıra getirir."""
    dizi = np.asarray(veri, dtype=np.float32)
    if dizi.ndim != 2 or dizi.shape[1] != KANAL_SAYISI:
        raise ValueError(f"Beklenen şekil (N, {KANAL_SAYISI}), gelen: {dizi.shape}")
    if dizi.shape[0] == 0:
        raise ValueError("Boş IMU penceresi işlenemez")

    # Sabit yerçekimi ve sensör sapmasını (DC) float64 hassasiyetiyle kaldır
    dizi_64 = np.asarray(veri, dtype=np.float64)
    dizi = (dizi_64 - dizi_64.mean(axis=0, keepdims=True)).astype(np.float32)

    if dizi.shape[0] >= uzunluk:
        return np.ascontiguousarray(dizi[:uzunluk])
    eksik = uzunluk - dizi.shape[0]
    return np.pad(dizi, ((0, eksik), (0, 0)), mode="constant", constant_values=0.0)


def spektrogram_hesapla(
    veri: np.ndarray,
    kanal_ort: Sequence[float] | None = None,
    kanal_std: Sequence[float] | None = None,
) -> np.ndarray:
    """(N, 6) ham IMU penceresini (6, 64, 32) float32 log-genlik spektrogramına dönüştürür."""
    pencere = pencere_hazirla(veri, PENCERE_ORNEK)  # (512, 6)
    kanallar = pencere.T  # (6, 512)

    # Kayan pencereler: (6, 33, 128) → ilk 32 çerçeve: (6, 32, 128)
    cerceveler = np.lib.stride_tricks.sliding_window_view(kanallar, N_FFT, axis=1)
    cerceveler = cerceveler[:, ::ADIM_ORNEK, :][:, :ZAMAN_CERCEVESI, :]
    pencere_carpilmis = cerceveler * _HANN[None, None, :]

    # Gerçek FFT: (6, 32, 65) → DC (0 Hz) at → (6, 32, 64) → (6, 64, 32)
    genlik = np.abs(np.fft.rfft(pencere_carpilmis, axis=-1))[..., 1:]
    spek = np.log1p(genlik).transpose(0, 2, 1).astype(np.float32, copy=False)

    if kanal_ort is not None and kanal_std is not None:
        ort = np.asarray(kanal_ort, dtype=np.float32).reshape(KANAL_SAYISI, 1, 1)
        std = np.asarray(kanal_std, dtype=np.float32).reshape(KANAL_SAYISI, 1, 1)
        spek = (spek - ort) / np.maximum(std, 1e-6)

    return np.ascontiguousarray(spek)


def csv_oku(yol: Path) -> np.ndarray:
    """`kaydet.py` biçimindeki (başlıklı) ya da doğrudan 6 sütunlu IMU CSV dosyasını okur."""
    satirlar: list[list[float]] = []
    with open(yol, encoding="utf-8", newline="") as dosya:
        okuyucu = csv.reader(dosya)
        ilk = next(okuyucu, None)
        if ilk is None:
            raise ValueError(f"Boş CSV dosyası: {yol}")

        indeksler: list[int]
        if all(ad in ilk for ad in KANAL_ADLARI):
            indeksler = [ilk.index(ad) for ad in KANAL_ADLARI]
        else:
            # Başlıksız 6 sütunlu dosya denemesi
            if len(ilk) < KANAL_SAYISI:
                raise ValueError(f"CSV sütunları eksik ({yol}): {ilk}")
            indeksler = list(range(len(ilk) - KANAL_SAYISI, len(ilk)))
            try:
                satirlar.append([float(ilk[i]) for i in indeksler])
            except ValueError as hata:
                raise ValueError(f"CSV başlığı beklenen kanal adlarını içermiyor ({yol}): {ilk}") from hata

        for satir in okuyucu:
            if not satir:
                continue
            satirlar.append([float(satir[i]) for i in indeksler])

    if not satirlar:
        raise ValueError(f"CSV içinde örnek satırı yok: {yol}")
    return np.asarray(satirlar, dtype=np.float32)


def kaydi_pencerele(
    veri: np.ndarray,
    tasma_anlari: Sequence[int] = (),
    pencere: int = PENCERE_ORNEK,
    kaydirma: int = 128,
) -> list[np.ndarray]:
    """Uzun bir kaydı FIFO taşma noktalarını AŞMADAN pencerelere böler."""
    if kaydirma <= 0 or pencere <= 0:
        raise ValueError("pencere ve kaydirma pozitif olmalı")

    sinirlar = sorted({0, len(veri), *(t for t in tasma_anlari if 0 < t < len(veri))})
    pencereler: list[np.ndarray] = []
    for bas, son in zip(sinirlar, sinirlar[1:]):
        parca = veri[bas:son]
        for i in range(0, len(parca) - pencere + 1, kaydirma):
            pencereler.append(np.ascontiguousarray(parca[i:i + pencere]))
    return pencereler
