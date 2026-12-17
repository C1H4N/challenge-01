"""Kartta kaydedilen oturumlardan test-seti/ klasörünü yazar (bilgisayarda ya da kartta çalışır; yalnız numpy).

Örnek:
    python training/iz_test_seti.py --oturum veri/son_test.jsonl --asama test --cikti test-seti

Test seti, modelin eğitiminde HİÇ kullanılmamış bir oturumdan oluşturulmalıdır (başka gün, kart söküp takılmış,
mümkünse eğitimde olmayan bir kişi). Her örnek, vuruşu içeren ham 1,4 sn'lik kayıttır; değerlendirme vuruşu kendisi
bulur, yani vuruş tespiti de ölçüme dahildir.

Biçim:
    test-seti/ornekler/<bolge>_<no>.csv   ax_g, ay_g, az_g, gx_dps, gy_dps, gz_dps (≈1136 Hz)
    test-seti/etiketler.csv               dosya_adi,deger   (deger = sınıf adı)
    test-seti/siniflar.txt                sınıf adları, satır başına bir tane
"""

from __future__ import annotations

import argparse
import csv
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from iz_veri import oturum_oku  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iz import SUTUNLAR  # noqa: E402

TR = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def dosya_adi_kok(sinif: str) -> str:
    """'sağ-üst' → 'sag-ust' (dosya adları yalnızca [a-z0-9_-])."""
    sade = unicodedata.normalize("NFKD", sinif.translate(TR)).encode("ascii", "ignore").decode().lower()
    return "".join(c if (c.isalnum() or c in "-_") else "-" for c in sade)


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--oturum", type=Path, nargs="+", required=True)
    a.add_argument("--asama", nargs="+", default=["test"], help="alınacak aşamalar (varsayılan: test)")
    a.add_argument("--cikti", type=Path, default=Path("test-seti"))
    a.add_argument("--en-cok", type=int, default=500, help="en fazla örnek sayısı")
    ayar = a.parse_args(argv)

    ornekler_dizini = ayar.cikti / "ornekler"
    ornekler_dizini.mkdir(parents=True, exist_ok=True)
    for eski in ornekler_dizini.glob("*.csv"):
        eski.unlink()

    satirlar, sayac = [], Counter()
    for yol in ayar.oturum:
        _, kayitlar = oturum_oku(yol)
        for k in kayitlar:
            if k.get("asama") not in ayar.asama or not k.get("etiket") or len(satirlar) >= ayar.en_cok:
                continue
            sinif = k["etiket"]
            sayac[sinif] += 1
            ad = f"{dosya_adi_kok(sinif)}_{sayac[sinif]:03d}.csv"
            with open(ornekler_dizini / ad, "w", newline="", encoding="utf-8") as dosya:
                yazici = csv.writer(dosya)
                yazici.writerow(SUTUNLAR)
                yazici.writerows([[f"{v:.5f}" for v in satir[:6]] for satir in k["ham"]])
            satirlar.append((ad, sinif))

    with open(ayar.cikti / "etiketler.csv", "w", newline="", encoding="utf-8") as dosya:
        yazici = csv.writer(dosya)
        yazici.writerow(["dosya_adi", "deger"])
        yazici.writerows(satirlar)
    (ayar.cikti / "siniflar.txt").write_text("\n".join(sorted(sayac)) + "\n", encoding="utf-8")
    print(f"{len(satirlar)} örnek yazıldı → {ayar.cikti}: {dict(sayac)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
