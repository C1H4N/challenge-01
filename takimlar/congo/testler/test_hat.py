"""Sinyal işleme, metrik, Mahalanobis anomali, test seti ve değerlendirme hattı testleri.

Kart gerektirmez. Takım klasöründen:
    python -m unittest discover -s testler -v
"""

from __future__ import annotations

import csv
import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TAKIM_KOKU = Path(__file__).resolve().parents[1]
REPO_KOKU = TAKIM_KOKU.parents[1]
sys.path.insert(0, str(TAKIM_KOKU / "src"))
sys.path.insert(0, str(TAKIM_KOKU / "training"))
sys.path.insert(0, str(REPO_KOKU / "olcum"))

from cikarim import BEKLENEN_TIDL_BASLIK, MahalanobisAnomali, tidl_baslik_dogrula  # noqa: E402
from degerlendir import degerlendir  # noqa: E402
from metrikler import auroc_hesapla, bootstrap_guven_araligi, gecikme_ozeti, sinif_metrikleri  # noqa: E402
from spektrogram import GIRIS_SEKLI, PENCERE_ORNEK, csv_oku, kaydi_pencerele, spektrogram_hesapla  # noqa: E402
import test_seti_hazirla  # noqa: E402


class SpektrogramTesti(unittest.TestCase):
    def test_sekil_ve_egim_bagimsizligi(self):
        t = np.arange(PENCERE_ORNEK, dtype=np.float32) / 562.5
        sinyal = np.zeros((PENCERE_ORNEK, 6), dtype=np.float32)
        sinyal[:, 0] = 0.2 * np.sin(2 * np.pi * 40.0 * t)
        sinyal[:, 2] = 1.0  # yerçekimi Z'de

        egik = sinyal.copy()
        egik[:, 0] += 0.7  # farklı sabit duruş açısı (DC kayması)
        egik[:, 2] -= 0.3

        s1 = spektrogram_hesapla(sinyal)
        s2 = spektrogram_hesapla(egik)
        self.assertEqual(s1.shape, GIRIS_SEKLI)
        self.assertEqual(s1.dtype, np.float32)
        np.testing.assert_allclose(s1, s2, atol=1e-5)

    def test_kisa_pencere_sifir_doldurulur(self):
        kisa = np.ones((200, 6), dtype=np.float32)
        spek = spektrogram_hesapla(kisa)
        self.assertEqual(spek.shape, GIRIS_SEKLI)

    def test_tasma_noktasi_asilmaz(self):
        veri = np.zeros((1500, 6), dtype=np.float32)
        # 600. örnekte taşma → ilk segment [0:600] 1 pencere (512), ikinci [600:1500] 4 pencere
        pencereler = kaydi_pencerele(veri, tasma_anlari=[600], pencere=512, kaydirma=128)
        self.assertEqual(len(pencereler), 5)
        self.assertTrue(all(p.shape == (512, 6) for p in pencereler))


class MetrikTesti(unittest.TestCase):
    def test_makro_f1_ve_karisiklik(self):
        gercek = [0, 0, 1, 1, 2, 2]
        tahmin = [0, 0, 1, 2, 2, 2]
        rapor = sinif_metrikleri(gercek, tahmin, 3)
        self.assertAlmostEqual(rapor["dogruluk"], 5 / 6, places=5)
        self.assertEqual(rapor["karisiklik_matrisi"], [[2, 0, 0], [0, 1, 1], [0, 0, 2]])
        # F1: sinif 0 = 1.0, sinif 1 = 2/3, sinif 2 = 4/5 → ort = (1 + 2/3 + 0.8) / 3
        self.assertAlmostEqual(rapor["makro_f1"], (1.0 + 2 / 3 + 0.8) / 3, places=5)

    def test_bootstrap_sinirlari(self):
        gercek = [0, 0, 0, 1, 1, 1, 2, 2, 2] * 4
        tahmin = gercek.copy()
        tahmin[0] = 1
        alt, ust = bootstrap_guven_araligi(gercek, tahmin, 3, tekrar=200, tohum=0)
        self.assertLessEqual(alt, ust)
        self.assertGreater(alt, 0.5)

    def test_auroc_mukemmel_ve_ters(self):
        self.assertEqual(auroc_hesapla([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(auroc_hesapla([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertEqual(auroc_hesapla([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)
        self.assertIsNone(auroc_hesapla([0, 0, 0], [0.1, 0.2, 0.3]))

    def test_gecikme_ozeti(self):
        ozet = gecikme_ozeti([10.0, 10.0, 20.0, 20.0])
        self.assertAlmostEqual(ozet["gecikme_ort_ms"], 15.0)
        self.assertAlmostEqual(ozet["fps"], 1000.0 / 15.0, places=2)


class AnomaliVeBaslikTesti(unittest.TestCase):
    def test_min_mahalanobis_bilinenleri_dusuk_bilinmeyeni_yuksek_skorlar(self):
        rng = np.random.default_rng(7)
        c0 = rng.normal(loc=[0.0, 0.0, 0.0], scale=0.2, size=(50, 3))
        c1 = rng.normal(loc=[6.0, 0.0, 0.0], scale=0.2, size=(50, 3))  # bilinen arıza / kapalı
        gommeler = np.vstack([c0, c1])
        etiketler = [0] * 50 + [1] * 50

        kal = MahalanobisAnomali.uydur(gommeler, etiketler, ["normal", "bilinen_ariza"])
        anomali = MahalanobisAnomali(kal["sinif_ortalamalari"], kal["ters_kovaryans"], kal["esik"])

        skor_normal = anomali.skor(np.array([0.05, -0.05, 0.0]))
        skor_bilinen = anomali.skor(np.array([6.05, 0.02, -0.01]))
        skor_bilinmeyen = anomali.skor(np.array([3.0, 8.0, -5.0]))

        self.assertLess(skor_normal, 2.0)
        self.assertLess(skor_bilinen, 2.0)  # bilinen ikinci sınıf "bilinmeyen" sayılmamalı
        self.assertGreater(skor_bilinmeyen, 20.0)

    def test_tidl_baslik_kontrolu(self):
        with tempfile.TemporaryDirectory() as gecici:
            dizin = Path(gecici)
            (dizin / "subgraph_0_tidl_net.bin").write_bytes(struct.pack("<I", BEKLENEN_TIDL_BASLIK) + b"\x00" * 8)
            ok, _ = tidl_baslik_dogrula(dizin)
            self.assertTrue(ok)

            (dizin / "subgraph_0_tidl_net.bin").write_bytes(struct.pack("<I", 0xDEADBEEF) + b"\x00" * 8)
            ok, _ = tidl_baslik_dogrula(dizin)
            self.assertFalse(ok)


class DegerlendirmeVeTestSetiTesti(unittest.TestCase):
    def test_test_seti_hazirla_ve_degerlendir_calistir_uyumlu(self):
        from calistir import sonucu_dogrula

        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            oturum = kok / "oturum1"
            oturum.mkdir()

            # 2 bilinen sınıf + 1 bilinmeyen kayıt oluştur
            for sinif, frekans in (("normal", 20.0), ("ariza", 75.0), ("bilinmeyen", 140.0)):
                csv_yolu = oturum / f"o1_{sinif}_20261215-120000.csv"
                t = np.arange(900, dtype=np.float32) / 562.5
                with open(csv_yolu, "w", encoding="utf-8", newline="") as dosya:
                    w = csv.writer(dosya)
                    w.writerow(["ornek", "t_nominal_s", "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"])
                    for i, ti in enumerate(t):
                        ax = 0.2 * float(np.sin(2 * np.pi * frekans * ti))
                        w.writerow([i, f"{ti:.6f}", f"{ax:.6f}", "0.0", "1.0", "0.0", "0.0", "0.0"])
                (csv_yolu.with_suffix(".json")).write_text(
                    json.dumps({"sinif": sinif, "oturum": "o1", "tasma_anlari": [], "sahte": True}),
                    encoding="utf-8",
                )

            test_seti = kok / "test-seti"
            ozet = test_seti_hazirla.hazirla([oturum], test_seti, kaydirma=256, en_fazla=30, sahte_izin=True)
            self.assertEqual(ozet["bilinen_siniflar"], ["ariza", "normal"])
            self.assertGreaterEqual(ozet["toplam"], 6)

            # Sahte çıkarım motoru: yüksek frekans enerjisine göre sınıflandır ve gömme üret
            class SahteMotor:
                aktif_saglayicilar = ["CPUExecutionProvider"]

                def calistir(self, spek: np.ndarray):
                    # spek: (6, 64, 32), kanal 0 frekans profili
                    profil = spek[0].mean(axis=1)
                    tepe = int(np.argmax(profil))
                    if tepe < 12:
                        return np.array([0.05, 0.95], dtype=np.float32), np.array([0.0, 0.0], dtype=np.float32)
                    if tepe < 24:
                        return np.array([0.95, 0.05], dtype=np.float32), np.array([5.0, 0.0], dtype=np.float32)
                    return np.array([0.5, 0.5], dtype=np.float32), np.array([0.0, 10.0], dtype=np.float32)

                def kapat(self):
                    pass

            model_dizini = kok / "model"
            model_dizini.mkdir()
            (model_dizini / "model_meta.json").write_text(
                json.dumps({"siniflar": ["ariza", "normal"], "kanal_ort": [0.0] * 6, "kanal_std": [1.0] * 6}),
                encoding="utf-8",
            )
            kal = {
                "sinif_ortalamalari": {"ariza": [5.0, 0.0], "normal": [0.0, 0.0]},
                "ters_kovaryans": [[1.0, 0.0], [0.0, 1.0]],
                "esik": 3.0,
            }
            (model_dizini / "anomali_kalibrasyon.json").write_text(json.dumps(kal), encoding="utf-8")

            sonuc_yolu = kok / "cikti" / "sonuc.json"
            sonuc = degerlendir(
                test_seti=test_seti,
                model_dizini=model_dizini,
                cikti_yolu=sonuc_yolu,
                calistirici="cpu",
                motor=SahteMotor(),
                isinma_sayisi=1,
                bootstrap_tekrar=50,
            )

            # olcum/calistir.py doğrulayıcısından birebir geçmeli!
            dogrulanan = sonucu_dogrula(sonuc_yolu)
            self.assertEqual(dogrulanan["metrik_adi"], "Makro-F1")
            self.assertEqual(dogrulanan["metrik_degeri"], 1.0)
            self.assertEqual(sonuc["ek_metrikler"]["bilinmeyen_auroc"], 1.0)
            self.assertTrue((sonuc_yolu.parent / "ayrintili_rapor.json").is_file())


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch kurulu değil")
class ModelTesti(unittest.TestCase):
    def test_spektrogram_cnn_ileri_gecis(self):
        import torch
        from model import SpektrogramCNN

        m = SpektrogramCNN(sinif_sayisi=5)
        x = torch.randn(2, 6, 64, 32)
        logitler, gomme = m(x)
        self.assertEqual(tuple(logitler.shape), (2, 5))
        self.assertEqual(tuple(gomme.shape), (2, 128))


if __name__ == "__main__":
    unittest.main()
