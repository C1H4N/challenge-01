"""Kartta deney.py ile kaydedilen oturumları (JSONL) eğitim veri setine çevirir.

Her JSONL dosyasının ilk satırı oturum bilgisi, sonraki satırlar bir vuruş penceresidir:
{"asama": "eğitim" | "test", "etiket": "sol-üst", "hz": 1136.5, "ham": [[ax, ay, az, gx, gy, gz], ...]}
Ham kayıtlar repoya girmez; kartta takım reposunun deney klasöründe (veri/f9/) durur.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iz import VurusYok, ozellik, vurus_penceresi  # noqa: E402


@dataclass
class VeriSeti:
    X: np.ndarray                 # (N, 54) özellikler
    y: np.ndarray                 # (N,) sınıf adları
    oturum: np.ndarray            # (N,) oturum dosyası adı
    asama: np.ndarray             # (N,) "eğitim" / "test"
    atlanan: list[tuple[str, str, str]] = field(default_factory=list)  # (oturum, etiket, neden)


def oturum_oku(yol: Path) -> tuple[dict, list[dict]]:
    satirlar = Path(yol).read_text(encoding="utf-8").splitlines()
    if not satirlar:
        raise ValueError(f"Boş oturum dosyası: {yol}")
    return json.loads(satirlar[0]), [json.loads(s) for s in satirlar[1:] if s.strip()]


def veri_seti(yollar: list[Path], asamalar: tuple[str, ...] = ("eğitim", "test")) -> VeriSeti:
    X, y, oturum, asama, atlanan = [], [], [], [], []
    for yol in yollar:
        _, kayitlar = oturum_oku(yol)
        for k in kayitlar:
            if k.get("asama") not in asamalar or not k.get("etiket"):
                continue
            try:
                pencere, _, _ = vurus_penceresi(k["ham"])
            except VurusYok as hata:
                atlanan.append((Path(yol).name, k["etiket"], str(hata)))
                continue
            X.append(ozellik(pencere))
            y.append(k["etiket"])
            oturum.append(Path(yol).name)
            asama.append(k["asama"])
    if not X:
        raise ValueError("Seçilen oturumlarda kullanılabilir vuruş yok")
    return VeriSeti(np.stack(X), np.array(y), np.array(oturum), np.array(asama), atlanan)
