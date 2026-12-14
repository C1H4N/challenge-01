"""IMU altyapısının birim testleri — kart gerektirmez (sahte sensör).

Takım klasöründen:  python -m unittest discover -s testler -v
"""

from __future__ import annotations

import csv
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

KAYNAK = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(KAYNAK))

from imu.icm20948 import ICM20948, IMUHatasi  # noqa: E402
from imu.sahte import SahteICM20948  # noqa: E402
from imu import spi  # noqa: E402


class ElleSaat:
    """Testlerde zamanı elle ilerletmek için."""

    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def imu_kur(bolucu: int = 1, **sahte_ayarlari) -> tuple[ICM20948, SahteICM20948, ElleSaat]:
    saat = ElleSaat()
    sahte = SahteICM20948(saat=saat, **sahte_ayarlari)
    imu = ICM20948(sahte, bolucu=bolucu)
    imu.baslat()
    return imu, sahte, saat


class SpiSabitleri(unittest.TestCase):
    def test_aktarim_yapisi_32_bayt(self):
        self.assertEqual(spi.SPI_AKTARIM_BOYUTU, 32)

    def test_ioctl_numaralari_linux_ile_ayni(self):
        self.assertEqual(spi.SPI_IOC_MESSAGE_1, 0x40206B00)
        self.assertEqual(spi.SPI_IOC_WR_MODE, 0x40016B01)
        self.assertEqual(spi.SPI_IOC_WR_BITS_PER_WORD, 0x40016B03)
        self.assertEqual(spi.SPI_IOC_WR_MAX_SPEED_HZ, 0x40046B04)


class Surucu(unittest.TestCase):
    def test_kimlik_ve_baslatma(self):
        imu, _, _ = imu_kur()
        self.assertEqual(imu.kimlik(), 0xEA)

    def test_yanlis_kimlik_hata_verir(self):
        class BozukSpi(SahteICM20948):
            def aktar(self, veri):
                yanit = super().aktar(veri)
                return b"\x00\x00" if veri[0] == 0x80 else yanit  # WHO_AM_I okuması 0 döner

        with self.assertRaises(IMUHatasi):
            ICM20948(BozukSpi(saat=ElleSaat())).baslat()

    def test_bolucu_ve_olcek_registerlari(self):
        _, sahte, _ = imu_kur(bolucu=1)
        self.assertEqual(sahte.reg[(2, 0x11)], 1)  # ACCEL_SMPLRT_DIV_2
        self.assertEqual(sahte.reg[(2, 0x00)], 1)  # GYRO_SMPLRT_DIV
        self.assertEqual((sahte.reg[(2, 0x14)] >> 1) & 3, 2)  # ±8 g
        self.assertEqual((sahte.reg[(2, 0x01)] >> 1) & 3, 2)  # ±1000 dps
        self.assertAlmostEqual(sahte.hiz_hz(), 562.5)

    def test_fifo_bir_saniyede_nominal_kadar_ornek(self):
        imu, _, saat = imu_kur(bolucu=1)
        toplam = []
        for _ in range(100):  # 10 ms aralıklarla 1 sn
            saat.t += 0.01
            ornekler, tasma = imu.fifo_oku()
            self.assertFalse(tasma)
            toplam.extend(ornekler)
        self.assertAlmostEqual(len(toplam), imu.nominal_hiz_hz, delta=2)

    def test_cerceve_cozumu_yercekimi_bir_g(self):
        imu, _, saat = imu_kur()
        saat.t += 0.05
        ornekler, _ = imu.fifo_oku()
        self.assertTrue(ornekler)
        ort_z = sum(o.az for o in ornekler) / len(ornekler)
        self.assertAlmostEqual(ort_z, 1.0, delta=0.02)
        buyukluk = [math.sqrt(o.ax ** 2 + o.ay ** 2 + o.az ** 2) for o in ornekler]
        self.assertTrue(all(0.8 < b < 1.2 for b in buyukluk))

    def test_titresim_frekansi_korunur(self):
        imu, _, saat = imu_kur(bolucu=1, titresim_hz=25.0, genlik_g=0.2, gurultu_g=0.0)
        ornekler = []
        for _ in range(200):
            saat.t += 0.01
            ornekler.extend(imu.fifo_oku()[0])
        ax = [o.ax for o in ornekler]
        sifir_gecis = sum(1 for a, b in zip(ax, ax[1:]) if a < 0 <= b)
        sure = len(ax) / imu.nominal_hiz_hz
        self.assertAlmostEqual(sifir_gecis / sure, 25.0, delta=1.0)

    def test_tasma_algilanir_ve_toparlanir(self):
        imu, _, saat = imu_kur(bolucu=0)
        saat.t += 1.0  # okumadan 1 sn: 512 baytlık FIFO taşar
        ornekler, tasma = imu.fifo_oku()
        self.assertTrue(tasma)
        self.assertEqual(ornekler, [])
        self.assertEqual(imu.tasma_sayisi, 1)
        saat.t += 0.01
        ornekler, tasma = imu.fifo_oku()
        self.assertFalse(tasma)
        self.assertGreater(len(ornekler), 5)

    def test_tek_okumada_spi_siniri_asilmaz(self):
        imu, sahte, saat = imu_kur(bolucu=0, fifo_boyutu=8192)
        saat.t += 0.5
        ornekler, _ = imu.fifo_oku()
        self.assertLessEqual(len(ornekler) * 12 + 1, spi.EN_BUYUK_AKTARIM)

    def test_gecersiz_ayarlar(self):
        with self.assertRaises(ValueError):
            ICM20948(SahteICM20948(), ivme_g=3)
        with self.assertRaises(ValueError):
            ICM20948(SahteICM20948(), bolucu=300)


class Kaydedici(unittest.TestCase):
    def test_sahte_kayit_csv_ve_meta(self):
        import kaydet

        with tempfile.TemporaryDirectory() as gecici:
            ayarlar = kaydet.arguman_al(["--sahte", "--oturum", "deneme", "--sinif", "normal", "--sure", "0.5",
                                         "--geri-sayim", "0", "--etiket", "hiz=2", "--cikti", gecici])
            csv_yolu = kaydet.kaydet(ayarlar)
            with open(csv_yolu, encoding="utf-8") as dosya:
                satirlar = list(csv.reader(dosya))
            self.assertEqual(satirlar[0], kaydet.SUTUNLAR)
            self.assertGreater(len(satirlar) - 1, 200)  # ~562 Hz × 0,5 sn
            meta = json.loads(csv_yolu.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(meta["sinif"], "normal")
            self.assertEqual(meta["etiketler"], {"hiz": "2"})
            self.assertTrue(meta["sahte"])
            self.assertEqual(meta["ornek_sayisi"], len(satirlar) - 1)

    def test_gecersiz_sinif_adi_reddedilir(self):
        import kaydet

        with self.assertRaises(SystemExit):
            kaydet.arguman_al(["--oturum", "o1", "--sinif", "Dengesiz Fan"])


if __name__ == "__main__":
    unittest.main()
