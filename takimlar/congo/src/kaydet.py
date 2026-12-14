#!/usr/bin/env python3
"""Etiketli IMU kaydı: ham örnekler CSV'ye, kayıt koşulları JSON'a yazılır.

Kartta (IMU'ya erişim root ister):
    sudo python3 src/kaydet.py --oturum o1 --sinif normal --etiket hiz=2 --etiket montaj=a --sure 60

PC'de sahte sensörle deneme:
    python src/kaydet.py --sahte --oturum deneme --sinif normal --sure 5 --cikti veri

Çıktı: <cikti>/<oturum>/<oturum>_<sinif>_<tarih-saat>.csv ve aynı adlı .json
Varsayılan çıktı klasörü repo dışındadır (~/congo-veri): ham veri repoya girmez.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from imu import imu_ac  # noqa: E402

AD = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
ETIKET_ANAHTARI = re.compile(r"^[a-z0-9_]+$")
SUTUNLAR = ["ornek", "t_nominal_s", "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"]


def ev_klasoru() -> Path:
    """sudo ile çalışırken /root yerine komutu çalıştıran kullanıcının ev klasörü."""
    kullanici = os.environ.get("SUDO_USER")
    if kullanici:
        import pwd
        return Path(pwd.getpwnam(kullanici).pw_dir)
    return Path.home()


def sahiplik_ver(*yollar: Path) -> None:
    """sudo ile yazılan dosyalar normal kullanıcıya ait olsun (silmek için sudo gerekmesin)."""
    kullanici = os.environ.get("SUDO_USER")
    if not kullanici or not hasattr(os, "chown"):
        return
    import pwd
    bilgi = pwd.getpwnam(kullanici)
    for yol in yollar:
        os.chown(yol, bilgi.pw_uid, bilgi.pw_gid)


def etiketleri_ayristir(liste: list[str]) -> dict[str, str]:
    etiketler = {}
    for oge in liste:
        anahtar, ayrac, deger = oge.partition("=")
        if not ayrac or not ETIKET_ANAHTARI.match(anahtar) or not deger:
            raise SystemExit(f"Geçersiz etiket: {oge!r} (biçim: anahtar=deger, ör. hiz=2)")
        etiketler[anahtar] = deger
    return etiketler


def git_surumu() -> str | None:
    try:
        sonuc = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent,
                               capture_output=True, text=True, timeout=5)
        return sonuc.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def arguman_al(argv: list[str] | None = None) -> argparse.Namespace:
    a = argparse.ArgumentParser(description="Etiketli IMU kaydı (CSV + JSON).")
    a.add_argument("--oturum", required=True, help="kayıt oturumu, ör. o1 (test seti için ayrı oturum açın)")
    a.add_argument("--sinif", required=True, help="etiket/sınıf adı, ör. normal, dengesiz")
    a.add_argument("--etiket", action="append", default=[], metavar="ANAHTAR=DEGER",
                   help="ek koşul, birden çok kez: --etiket hiz=2 --etiket montaj=a")
    a.add_argument("--sure", type=float, default=30.0, help="kayıt süresi, saniye (varsayılan 30)")
    a.add_argument("--geri-sayim", type=int, default=3, help="kayıttan önce bekleme, saniye (varsayılan 3)")
    a.add_argument("--not", dest="aciklama", default="", help="serbest açıklama, meta veriye yazılır")
    a.add_argument("--cikti", type=Path, default=None, help="çıktı klasörü (varsayılan ~/congo-veri)")
    a.add_argument("--aygit", default="/dev/spidev0.3", help="SPI aygıtı (varsayılan /dev/spidev0.3)")
    a.add_argument("--bolucu", type=int, default=1, help="örnekleme bölücüsü: hız = 1125/(1+bölücü) Hz (varsayılan 1 → ~562 Hz)")
    a.add_argument("--ivme-g", type=int, default=8, choices=[2, 4, 8, 16])
    a.add_argument("--jiro-dps", type=int, default=1000, choices=[250, 500, 1000, 2000])
    a.add_argument("--sahte", action="store_true", help="gerçek sensör yerine sahte sensör (PC'de deneme)")
    ayarlar = a.parse_args(argv)
    for alan in ("oturum", "sinif"):
        if not AD.match(getattr(ayarlar, alan)):
            a.error(f"--{alan} yalnızca küçük harf, rakam ve tire içermeli")
    return ayarlar


def kaydet(ayarlar: argparse.Namespace) -> Path:
    etiketler = etiketleri_ayristir(ayarlar.etiket)
    klasor = (ayarlar.cikti or ev_klasoru() / "congo-veri") / ayarlar.oturum
    klasor.mkdir(parents=True, exist_ok=True)
    zaman = datetime.now().strftime("%Y%m%d-%H%M%S")
    csv_yolu = klasor / f"{ayarlar.oturum}_{ayarlar.sinif}_{zaman}.csv"
    json_yolu = csv_yolu.with_suffix(".json")

    imu = imu_ac(sahte=ayarlar.sahte, aygit=ayarlar.aygit, ivme_g=ayarlar.ivme_g,
                 jiro_dps=ayarlar.jiro_dps, bolucu=ayarlar.bolucu)
    tasma_anlari: list[int] = []
    try:
        kimlik, sicaklik = imu.kimlik(), imu.sicaklik_c()
        nominal = imu.nominal_hiz_hz
        for kalan in range(ayarlar.geri_sayim, 0, -1):
            print(f"Kayıt {kalan} sn sonra başlıyor...", flush=True)
            time.sleep(1)
        imu.fifo_sifirla()
        baslangic = datetime.now().astimezone()
        t0 = son_rapor = time.monotonic()
        ornek_no = 0
        with open(csv_yolu, "w", newline="", encoding="utf-8") as dosya:
            yazici = csv.writer(dosya)
            yazici.writerow(SUTUNLAR)
            while (gecen := time.monotonic() - t0) < ayarlar.sure:
                ornekler, tasma = imu.fifo_oku()
                if tasma:
                    tasma_anlari.append(ornek_no)
                for o in ornekler:
                    yazici.writerow([ornek_no, f"{ornek_no / nominal:.6f}", *(f"{v:.6f}" for v in o)])
                    ornek_no += 1
                if time.monotonic() - son_rapor >= 1.0:
                    son_rapor = time.monotonic()
                    print(f"\r  {gecen:5.1f} sn | {ornek_no:7d} örnek | {ornek_no / max(gecen, 1e-9):7.1f} Hz | "
                          f"taşma {len(tasma_anlari)}", end="", flush=True)
                time.sleep(0.004)
            # Süre dolduğunda FIFO'da kalanları da al; ölçülen hız ancak böyle doğru çıkar.
            ornekler, tasma = imu.fifo_oku()
            gecen = time.monotonic() - t0
            if tasma:
                tasma_anlari.append(ornek_no)
            for o in ornekler:
                yazici.writerow([ornek_no, f"{ornek_no / nominal:.6f}", *(f"{v:.6f}" for v in o)])
                ornek_no += 1
    finally:
        imu.kapat()
    print()

    meta = {
        "sinif": ayarlar.sinif,
        "oturum": ayarlar.oturum,
        "etiketler": etiketler,
        "aciklama": ayarlar.aciklama,
        "baslangic": baslangic.isoformat(timespec="seconds"),
        "sure_s": round(gecen, 3),
        "ornek_sayisi": ornek_no,
        "nominal_hiz_hz": round(nominal, 3),
        "olculen_hiz_hz": round(ornek_no / gecen, 3) if gecen else None,
        "tasma_sayisi": len(tasma_anlari),
        "tasma_anlari": tasma_anlari,  # bu örnek numaralarından önce veri kaybı var; pencereler bunları aşmamalı
        "imu": {**imu.ayarlar(), "aygit": "sahte" if ayarlar.sahte else ayarlar.aygit,
                "kimlik": f"0x{kimlik:02X}", "sicaklik_c": round(sicaklik, 2)},
        "sahte": ayarlar.sahte,
        "yazilim": git_surumu(),
        "sutunlar": SUTUNLAR,
    }
    json_yolu.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sahiplik_ver(klasor, csv_yolu, json_yolu)

    print(f"Kaydedildi: {csv_yolu}")
    print(f"  {ornek_no} örnek, {meta['olculen_hiz_hz']} Hz (nominal {meta['nominal_hiz_hz']}), taşma {len(tasma_anlari)}")
    if tasma_anlari:
        print("  UYARI: FIFO taşması oldu, veri kaybı var. Kartta başka yük çalıştırmayın ya da bölücüyü artırın.")
    return csv_yolu


if __name__ == "__main__":
    kaydet(arguman_al())
