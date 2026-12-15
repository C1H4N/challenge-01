"""Sınıflandırma, anomali tespiti ve gecikme metrikleri (yalnızca numpy + standart kütüphane).

Kart üzerinde scikit-learn ya da scipy bağımlılığı gerektirmeden Makro-F1, sınıf başına
duyarlılık/kesinlik/kaçırma oranı, karışıklık matrisi, bootstrap %95 güven aralığı ve
bilinmeyen arıza için ROC-AUC (AUROC) hesaplar.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def sinif_metrikleri(
    gercek: Sequence[int],
    tahmin: Sequence[int],
    sinif_sayisi: int,
) -> dict:
    """Bilinen sınıflar için karışıklık matrisi, sınıf bazlı metrikler ve Makro-F1."""
    if len(gercek) != len(tahmin) or len(gercek) == 0:
        raise ValueError("gercek ve tahmin boş olmamalı ve eşit uzunlukta olmalı")

    y_g = np.asarray(gercek, dtype=np.int64)
    y_t = np.asarray(tahmin, dtype=np.int64)
    matris = np.zeros((sinif_sayisi, sinif_sayisi), dtype=np.int64)
    for g, t in zip(y_g, y_t):
        if 0 <= g < sinif_sayisi and 0 <= t < sinif_sayisi:
            matris[g, t] += 1

    siniflar = []
    f1_listesi = []
    for c in range(sinif_sayisi):
        tp = int(matris[c, c])
        fp = int(matris[:, c].sum() - tp)
        fn = int(matris[c, :].sum() - tp)
        destek = int(matris[c, :].sum())
        kesinlik = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        duyarlilik = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * kesinlik * duyarlilik / (kesinlik + duyarlilik)) if (kesinlik + duyarlilik) > 0 else 0.0
        if destek > 0:
            f1_listesi.append(f1)
        siniflar.append({
            "sinif_id": c,
            "destek": destek,
            "kesinlik": round(kesinlik, 6),
            "duyarlilik": round(duyarlilik, 6),
            "kacirma_orani": round(1.0 - duyarlilik, 6) if destek > 0 else None,
            "f1": round(f1, 6),
        })

    makro_f1 = float(np.mean(f1_listesi)) if f1_listesi else 0.0
    dogruluk = float(np.mean(y_g == y_t))
    return {
        "makro_f1": round(makro_f1, 6),
        "dogruluk": round(dogruluk, 6),
        "karisiklik_matrisi": matris.tolist(),
        "siniflar": siniflar,
    }


def bootstrap_guven_araligi(
    gercek: Sequence[int],
    tahmin: Sequence[int],
    sinif_sayisi: int,
    tekrar: int = 1000,
    tohum: int = 42,
) -> tuple[float, float]:
    """Makro-F1 için %95 bootstrap güven aralığı (alt, üst)."""
    y_g = np.asarray(gercek, dtype=np.int64)
    y_t = np.asarray(tahmin, dtype=np.int64)
    n = len(y_g)
    if n < 2:
        deger = sinif_metrikleri(gercek, tahmin, sinif_sayisi)["makro_f1"]
        return deger, deger

    rng = np.random.default_rng(tohum)
    skorlar = np.empty(tekrar, dtype=np.float64)
    for i in range(tekrar):
        idx = rng.integers(0, n, size=n)
        skorlar[i] = sinif_metrikleri(y_g[idx], y_t[idx], sinif_sayisi)["makro_f1"]
    alt, ust = np.percentile(skorlar, [2.5, 97.5])
    return round(float(alt), 6), round(float(ust), 6)


def auroc_hesapla(etiketler: Sequence[int], skorlar: Sequence[float]) -> float | None:
    """İkili anomali tespiti için ROC-AUC (1 = bilinmeyen anomali, 0 = bilinen sınıf).

    Eşit skorları ortalama sıra (Mann-Whitney U) ile doğru biçimde işler.
    """
    if len(etiketler) != len(skorlar) or len(etiketler) == 0:
        return None
    y = np.asarray(etiketler, dtype=np.int64)
    s = np.asarray(skorlar, dtype=np.float64)
    pozitif = int(np.sum(y == 1))
    negatif = int(np.sum(y == 0))
    if pozitif == 0 or negatif == 0:
        return None

    sira_idx = np.argsort(s, kind="mergesort")
    s_sirali = s[sira_idx]
    y_sirali = y[sira_idx]

    # Eşit skor gruplarına ortalama sıra (1 tabanlı) ata
    siralar = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sirali[j] == s_sirali[i]:
            j += 1
        ort_sira = 0.5 * ((i + 1) + j)
        siralar[i:j] = ort_sira
        i = j

    pozitif_sira_toplami = float(siralar[y_sirali == 1].sum())
    u = pozitif_sira_toplami - pozitif * (pozitif + 1) / 2.0
    return round(u / (pozitif * negatif), 6)


def gecikme_ozeti(sureler_ms: Sequence[float]) -> dict[str, float]:
    """Milisaniye listesinden ortalama, p95 gecikme ve FPS hesaplar."""
    if not sureler_ms:
        raise ValueError("Gecikme listesi boş olamaz")
    dizi = np.asarray(sureler_ms, dtype=np.float64)
    ort = float(np.mean(dizi))
    p95 = float(np.percentile(dizi, 95))
    fps = 1000.0 / ort if ort > 0 else 0.0
    return {
        "gecikme_ort_ms": round(ort, 4),
        "gecikme_p95_ms": round(p95, 4),
        "fps": round(fps, 3),
    }
