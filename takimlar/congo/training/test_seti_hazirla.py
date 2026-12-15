#!/usr/bin/env python3
"""Ham IMU test oturumlarını olcum/kontrol.py uyumlu test-seti/ klasörüne dönüştürür.

Örnek:
    python3 training/test_seti_hazirla.py \
        --oturumlar ~/congo-veri/test-gun2 \
        --cikti test-seti \
        --en-fazla 400

Kural: Test seti eğitimden AYRI oturum(lar)da kaydedilmiş olmalıdır; aynı oturumdan
pencere bölünmez. Dosya adları yalnızca `[a-z0-9_-]` içerir.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

TAKIM_KOKU = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TAKIM_KOKU / "src"))

from spektrogram import KANAL_ADLARI, PENCERE_ORNEK, csv_oku, kaydi_pencerele  # noqa: E402

GUVENLI_AD = re.compile(r"[^a-z0-9_-]+")


def temiz_ad(metin: str) -> str:
    return GUVENLI_AD.sub("_", metin.lower()).strip("_") or "ornek"


def pencere_csv_yaz(yol: Path, pencere: np.ndarray) -> None:
    with open(yol, "w", encoding="utf-8", newline="") as dosya:
        yazici = csv.writer(dosya)
        yazici.writerow(KANAL_ADLARI)
        for satir in pencere:
            yazici.writerow([f"{float(v):.6f}" for v in satir])


def hazirla(
    oturumlar: list[Path],
    cikti: Path,
    kaydirma: int = 256,
    en_fazla: int = 400,
    tohum: int = 42,
    sahte_izin: bool = False,
) -> dict:
    if en_fazla > 500:
        raise ValueError("kontrol.py 500'den fazla örnekte uyarı verir; --en-fazla ≤ 500 seçin")

    sinifa_gore: dict[str, list[tuple[str, np.ndarray]]] = {}
    for dizin in oturumlar:
        if not dizin.is_dir():
            raise FileNotFoundError(f"Oturum klasörü bulunamadı: {dizin}")
        for json_yolu in sorted(dizin.glob("*.json")):
            meta = json.loads(json_yolu.read_text(encoding="utf-8"))
            if meta.get("sahte") and not sahte_izin:
                raise ValueError(f"Sahte sensör kaydı gerçek test setine konamaz: {json_yolu}")
            csv_yolu = json_yolu.with_suffix(".csv")
            if not csv_yolu.is_file():
                continue
            sinif = meta["sinif"]
            veri = csv_oku(csv_yolu)
            pencereler = kaydi_pencerele(
                veri,
                tasma_anlari=meta.get("tasma_anlari", []),
                pencere=PENCERE_ORNEK,
                kaydirma=kaydirma,
            )
            kok = temiz_ad(f"{meta.get('oturum', dizin.name)}_{sinif}")
            sinifa_gore.setdefault(sinif, []).extend((kok, p) for p in pencereler)

    if not sinifa_gore:
        raise ValueError("Dönüştürülecek hiç pencere bulunamadı")

    # Sınıf başına dengeli üst sınır (toplam <= en_fazla)
    rng = np.random.default_rng(tohum)
    sinif_sayisi = len(sinifa_gore)
    sinif_basi_limit = max(1, en_fazla // sinif_sayisi)

    ornekler_dizini = cikti / "ornekler"
    ornekler_dizini.mkdir(parents=True, exist_ok=True)
    for eski in ornekler_dizini.glob("*.csv"):
        eski.unlink()

    bilinen_siniflar = sorted(s for s in sinifa_gore if s != "bilinmeyen")
    (cikti / "siniflar.txt").write_text("\n".join(bilinen_siniflar) + "\n", encoding="utf-8")

    satirlar: list[tuple[str, str]] = []
    sayaclar: dict[str, int] = {}
    for sinif in sorted(sinifa_gore):
        havuz = sinifa_gore[sinif]
        if len(havuz) > sinif_basi_limit:
            secilen_idx = sorted(rng.choice(len(havuz), size=sinif_basi_limit, replace=False).tolist())
            havuz = [havuz[i] for i in secilen_idx]
        sayaclar[sinif] = len(havuz)
        for no, (kok, pencere) in enumerate(havuz, 1):
            dosya_adi = f"{kok}_{no:04d}.csv"
            pencere_csv_yaz(ornekler_dizini / dosya_adi, pencere)
            satirlar.append((dosya_adi, sinif))

    with open(cikti / "etiketler.csv", "w", encoding="utf-8", newline="") as dosya:
        yazici = csv.writer(dosya)
        yazici.writerow(["dosya_adi", "deger"])
        yazici.writerows(satirlar)

    ozet = {"toplam": len(satirlar), "bilinen_siniflar": bilinen_siniflar, "dagilim": sayaclar}
    print(json.dumps(ozet, ensure_ascii=False, indent=2))
    return ozet


def arguman_al(argv: list[str] | None = None) -> argparse.Namespace:
    a = argparse.ArgumentParser(description="Ham IMU kayıtlarından test-seti/ oluşturur.")
    a.add_argument("--oturumlar", type=Path, nargs="+", required=True, help="Ayrı test oturumu klasörleri")
    a.add_argument("--cikti", type=Path, required=True, help="Hedef test-seti/ klasörü")
    a.add_argument("--kaydirma", type=int, default=256, help="Pencere kaydırma adımı (örnek)")
    a.add_argument("--en-fazla", type=int, default=400, help="En çok örnek sayısı (≤ 500)")
    a.add_argument("--tohum", type=int, default=42)
    return a.parse_args(argv)


if __name__ == "__main__":
    ayarlar = arguman_al()
    hazirla(ayarlar.oturumlar, ayarlar.cikti, ayarlar.kaydirma, ayarlar.en_fazla, ayarlar.tohum)
