"""Ham IMU kaydında vuruşu bulur ve vuruş tepesine hizalı pencereyi keser."""

from __future__ import annotations

from pathlib import Path

import numpy as np

ONCE = 16            # tepeden önceki örnek sayısı
SONRA = 128          # tepe dahil sonraki örnek sayısı (~1136 Hz'de ≈113 ms)
PENCERE_UZUNLUGU = ONCE + SONRA
EN_DUSUK_TEPE_G = 0.012   # 12 mg altı vuruş sayılmaz (durağan gürültü 3–4 mg)
GURULTU_KATI = 5.0        # tepe, kaydın ortanca sapmasının en az 5 katı olmalı
SUTUNLAR = ("ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps")


class VurusYok(ValueError):
    """Kayıtta belirgin bir vuruş yok ya da vuruş pencere sınırında."""


def vurus_penceresi(ham) -> tuple[np.ndarray, int, float]:
    """(N, ≥6) ham kayıttan (PENCERE_UZUNLUGU, 6) pencere, tepe indisi ve tepe şiddetini (g) döndürür.

    Her eksenden kaydın ortancası çıkarılır (yerçekimi ve jiroskop sapması gider); vuruş tepesi ivme büyüklüğünün
    en büyük olduğu örnektir.
    """
    a = np.asarray(ham, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] < 6:
        raise ValueError(f"Ham kayıt (N, 6) olmalı, gelen şekil: {a.shape}")
    a = a[:, :6] - np.median(a[:, :6], axis=0)
    siddet = np.sqrt((a[:, :3] ** 2).sum(axis=1))
    tepe = int(np.argmax(siddet))
    esik = max(EN_DUSUK_TEPE_G, GURULTU_KATI * float(np.median(siddet)))
    if siddet[tepe] < esik:
        raise VurusYok("Belirgin vuruş yok")
    if tepe < ONCE or tepe + SONRA > len(a):
        raise VurusYok("Vuruş pencere sınırında")
    return a[tepe - ONCE: tepe + SONRA], tepe, float(siddet[tepe])


def csv_oku(yol: Path) -> np.ndarray:
    """Başlık satırlı CSV (ax_g, ay_g, az_g, gx_dps, gy_dps, gz_dps) → (N, 6) float32."""
    veri = np.loadtxt(yol, delimiter=",", skiprows=1, dtype=np.float32, ndmin=2)
    if veri.shape[1] < 6:
        raise ValueError(f"{yol}: 6 sütun bekleniyordu, {veri.shape[1]} var")
    return veri[:, :6]
