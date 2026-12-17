"""Vuruş penceresinden 54 özellik: titreşimin zamanda nasıl söndüğü ve kısa aralıklarla ne kadar benzer kaldığı.

İvme (3 eksen) ve jiroskop (3 eksen) ayrı ayrı kendi toplam enerjilerine bölünür; böylece özellikler vuruşun
şiddetinden bağımsızdır (aynı bölgeye hafif ya da sert vurmak aynı özellikleri verir).
"""

from __future__ import annotations

import numpy as np

BANTLAR = ((0, 16), (16, 32), (32, 64), (64, 144))   # tepeden önce, ilk 14 ms, sonraki 28 ms, kalan 70 ms
GECIKMELER = (1, 2, 4, 8, 12)                         # özilinti gecikmeleri (örnek)
OZELLIK_SAYISI = 2 * 3 * (len(BANTLAR) + len(GECIKMELER))  # 54


def ozellik(pencere) -> np.ndarray:
    """(144, 6) vuruş penceresi → (54,) float32 özellik vektörü."""
    w = np.asarray(pencere, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != 6:
        raise ValueError(f"Pencere (L, 6) olmalı, gelen şekil: {w.shape}")
    cikti: list[float] = []
    for grup in (slice(0, 3), slice(3, 6)):
        g = w[:, grup]
        toplam = float((g ** 2).sum()) or 1.0
        for i in range(3):
            s = g[:, i]
            for bas, son in BANTLAR:
                cikti.append(float((s[bas:son] ** 2).sum()) / toplam)
            for k in GECIKMELER:
                cikti.append(float((s[:-k] * s[k:]).sum()) / toplam)
    return np.asarray(cikti, dtype=np.float32)
