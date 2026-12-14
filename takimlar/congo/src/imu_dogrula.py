#!/usr/bin/env python3
"""Kartta IMU öz-testi: aygıt, kimlik, örnekleme hızı, FIFO hizası ve ölçek doğru mu?

Kart masada hareketsizken:
    sudo python3 src/imu_dogrula.py

Fan çalışırken baskın titreşim frekanslarını görmek için (durağanlık denetimleri atlanır):
    sudo python3 src/imu_dogrula.py --titresim

PC'de sahte sensörle:
    python src/imu_dogrula.py --sahte

Çıkış kodu: tüm denetimler geçtiyse 0, aksi hâlde 1.
"""

from __future__ import annotations

import argparse
import glob
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from imu import imu_ac  # noqa: E402
from imu.icm20948 import JIRO_TEMEL_HZ  # noqa: E402

sonuclar: list[bool] = []


def denetim(ad: str, gecti: bool, ayrinti: str) -> None:
    sonuclar.append(gecti)
    print(f"  [{'GEÇTİ' if gecti else 'KALDI'}] {ad}: {ayrinti}")


def baskin_frekanslar(eksenler: list[list[float]], hiz_hz: float, adet: int = 3) -> list[tuple[float, float]] | None:
    """Eksenlerin genlik spektrumlarını toplar. |ivme| kullanılmaz: yerçekimine dik titreşim büyüklüğü
    neredeyse değiştirmez, bu yüzden yanal titreşim |ivme| spektrumunda kaybolur."""
    try:
        import numpy as np
    except ImportError:
        return None
    x = np.asarray(eksenler, dtype=np.float64)
    x = (x - x.mean(axis=1, keepdims=True)) * np.hanning(x.shape[1])
    genlik = np.abs(np.fft.rfft(x, axis=1)).sum(axis=0)
    frekans = np.fft.rfftfreq(x.shape[1], d=1.0 / hiz_hz)
    genlik[frekans < 2.0] = 0  # çok düşük frekansları (eğim, kayma) yok say
    sira = np.argsort(genlik)[::-1]
    secilen: list[tuple[float, float]] = []
    for i in sira:
        if all(abs(frekans[i] - f) > 1.5 for f, _ in secilen):
            secilen.append((float(frekans[i]), float(genlik[i])))
        if len(secilen) == adet:
            break
    return secilen


def main() -> int:
    a = argparse.ArgumentParser(description="IMU öz-testi")
    a.add_argument("--sure", type=float, default=5.0, help="ölçüm süresi, saniye")
    a.add_argument("--bolucu", type=int, default=1)
    a.add_argument("--aygit", default="/dev/spidev0.3")
    a.add_argument("--titresim", action="store_true", help="fan çalışırken: yalnızca hız ve frekans analizi")
    a.add_argument("--sahte", action="store_true")
    ayarlar = a.parse_args()

    print("1) SPI aygıtı")
    if ayarlar.sahte:
        print("  (sahte sensör)")
    else:
        aygitlar = sorted(glob.glob("/dev/spidev*"))
        print(f"  bulunan aygıtlar: {', '.join(aygitlar) or 'yok'}")
        denetim("aygıt var", ayarlar.aygit in aygitlar, ayarlar.aygit)
        if ayarlar.aygit not in aygitlar:
            return 1

    print("2) Kimlik ve sıcaklık")
    imu = imu_ac(sahte=ayarlar.sahte, aygit=ayarlar.aygit, bolucu=ayarlar.bolucu)
    try:
        denetim("WHO_AM_I", imu.kimlik() == 0xEA, f"0x{imu.kimlik():02X} (beklenen 0xEA)")
        sicaklik = imu.sicaklik_c()
        denetim("sıcaklık makul", 0 < sicaklik < 95, f"{sicaklik:.1f} °C")

        print(f"3) {ayarlar.sure:.0f} sn FIFO ölçümü")
        imu.fifo_sifirla()
        ornekler = []
        t0 = time.monotonic()
        while time.monotonic() - t0 < ayarlar.sure:
            yeni, _ = imu.fifo_oku()
            ornekler.extend(yeni)
            time.sleep(0.004)
        ornekler.extend(imu.fifo_oku()[0])  # FIFO'da kalanlar
        gecen = time.monotonic() - t0
    finally:
        imu.kapat()

    nominal = imu.nominal_hiz_hz
    olculen = len(ornekler) / gecen
    jiro_nominal = JIRO_TEMEL_HZ / (1 + ayarlar.bolucu)
    denetim("örnekleme hızı", abs(olculen - nominal) / nominal < 0.05,
            f"{olculen:.1f} Hz ölçüldü; nominal ivme {nominal:.1f} Hz, jiro {jiro_nominal:.1f} Hz")
    denetim("FIFO taşması yok", imu.tasma_sayisi == 0, f"{imu.tasma_sayisi} taşma")
    if not ornekler:
        print("Hiç örnek okunamadı.")
        return 1

    buyukluk = [math.sqrt(o.ax ** 2 + o.ay ** 2 + o.az ** 2) for o in ornekler]
    if not ayarlar.titresim:
        ort = statistics.fmean(buyukluk)
        denetim("|ivme| ≈ 1 g (ölçek ve FIFO hizası)", 0.95 < ort < 1.05,
                f"ortalama {ort:.4f} g, std {statistics.pstdev(buyukluk) * 1000:.2f} mg")
        for eksen in ("gx", "gy", "gz"):
            ort_j = statistics.fmean(getattr(o, eksen) for o in ornekler)
            denetim(f"{eksen} durağan", abs(ort_j) < 3.0, f"ortalama {ort_j:+.2f} °/sn")
        ivme_ort = [statistics.fmean(getattr(o, e) for o in ornekler) for e in ("ax", "ay", "az")]
        print(f"  yerçekimi yönü (g): x={ivme_ort[0]:+.3f} y={ivme_ort[1]:+.3f} z={ivme_ort[2]:+.3f}")

    print("4) Baskın titreşim frekansları (ivme X+Y+Z spektrumu)")
    tepeler = baskin_frekanslar([[getattr(o, e) for o in ornekler] for e in ("ax", "ay", "az")], olculen)
    if tepeler is None:
        print("  numpy yok; atlandı")
    else:
        for frekans, genlik in tepeler:
            print(f"  {frekans:7.2f} Hz  ({frekans * 60:7.0f} dev/dk)  genlik {genlik:.3g}")

    tumu = all(sonuclar)
    print(f"\nSonuç: {'tüm denetimler geçti' if tumu else 'KALDI olan denetimler var'}")
    return 0 if tumu else 1


if __name__ == "__main__":
    sys.exit(main())
