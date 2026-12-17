"""İZ hattının donanımsız testleri: vuruş tespiti, özellikler, model girdisi, metrikler ve uçtan uca akış.

Uçtan uca test (eğitim → ONNX → test seti → değerlendirme) PyTorch, scikit-learn ve onnx ister; bunlar kartta
kurulu olmadığı için orada atlanır (kartta çıkarım için yalnız numpy ve onnxruntime gerekir).
"""

from __future__ import annotations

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
from iz import (OZELLIK_SAYISI, PENCERE_UZUNLUGU, VurusYok, csv_oku, meta_dogrula, model_girdisi,  # noqa: E402
                ozellik, vurus_penceresi)
from metrikler import auroc_hesapla, bootstrap_guven_araligi, gecikme_ozeti, sinif_metrikleri  # noqa: E402

SINIFLAR = ["sağ-alt", "sağ-üst", "sol-alt", "sol-üst"]


def sentetik_kayit(rng: np.random.Generator, sinif_no: int = 0, siddet: float = 1.0, tepe: int = 700,
                   uzunluk: int = 1590) -> np.ndarray:
    """Durağan kart + sınıfa göre frekansı ve eksen dağılımı değişen sönümlü vuruş."""
    ham = rng.normal(scale=0.002, size=(uzunluk, 6))
    ham[:, 2] += 1.0
    t = np.arange(uzunluk - tepe)
    sonum = np.exp(-t / (15.0 + 8.0 * sinif_no))
    genlikler = np.roll(np.array([0.2, 0.4, 0.9, 20.0, 10.0, 5.0]), sinif_no)
    for eksen, genlik in enumerate(genlikler):
        ham[tepe:, eksen] += siddet * genlik * sonum * np.cos((0.25 + 0.12 * sinif_no) * (eksen + 1) * t)
    return ham


class VurusTesti(unittest.TestCase):
    def test_pencere_tepeye_hizali(self):
        ham = sentetik_kayit(np.random.default_rng(0), tepe=700)
        pencere, tepe, siddet = vurus_penceresi(ham)
        self.assertEqual(pencere.shape, (PENCERE_UZUNLUGU, 6))
        self.assertTrue(695 <= tepe <= 710)
        self.assertGreater(siddet, 0.5)

    def test_durgun_kayit_reddedilir(self):
        ham = np.random.default_rng(1).normal(scale=0.002, size=(1590, 6)) + [0, 0, 1, 0, 0, 0]
        with self.assertRaisesRegex(VurusYok, "Belirgin"):
            vurus_penceresi(ham)

    def test_sinira_yakin_vurus_reddedilir(self):
        ham = sentetik_kayit(np.random.default_rng(2), tepe=1550)
        with self.assertRaisesRegex(VurusYok, "sınır"):
            vurus_penceresi(ham)

    def test_csv_gidis_donus(self):
        ham = sentetik_kayit(np.random.default_rng(3)).astype(np.float32)
        with tempfile.TemporaryDirectory() as gecici:
            yol = Path(gecici) / "ornek.csv"
            np.savetxt(yol, ham, delimiter=",", header="ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps", comments="",
                       fmt="%.5f")
            self.assertTrue(np.allclose(csv_oku(yol), ham, atol=1e-5))


class OzellikTesti(unittest.TestCase):
    def test_boyut_ve_siddetten_bagimsizlik(self):
        rng = np.random.default_rng(4)
        hafif = ozellik(vurus_penceresi(sentetik_kayit(rng, siddet=0.3))[0])
        sert = ozellik(vurus_penceresi(sentetik_kayit(np.random.default_rng(4), siddet=3.0))[0])
        self.assertEqual(hafif.shape, (OZELLIK_SAYISI,))
        self.assertLess(float(np.abs(hafif - sert).max()), 0.02)  # yalnızca gürültü payı kadar fark

    def test_jiroskop_sifirsa_nan_yok(self):
        pencere = vurus_penceresi(sentetik_kayit(np.random.default_rng(5)))[0].copy()
        pencere[:, 3:] = 0.0
        x = ozellik(pencere)
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue((x[27:] == 0).all())

    def test_siniflar_ayrisiyor(self):
        rng = np.random.default_rng(6)
        a = ozellik(vurus_penceresi(sentetik_kayit(rng, 0))[0])
        b = ozellik(vurus_penceresi(sentetik_kayit(rng, 2))[0])
        self.assertGreater(float(np.abs(a - b).max()), 0.05)


class GirdiTesti(unittest.TestCase):
    META = {"siniflar": SINIFLAR, "girdi": "ozellik54", "ozellik_ort": [0.0] * 54, "ozellik_std": [1.0] * 54}

    def test_girdi_sekli(self):
        x = model_girdisi(sentetik_kayit(np.random.default_rng(7)), self.META)
        self.assertEqual(x.shape, (1, OZELLIK_SAYISI, 1, 1))
        self.assertEqual(x.dtype, np.float32)

    def test_meta_hatalari(self):
        with self.assertRaisesRegex(ValueError, "eksik"):
            meta_dogrula({"siniflar": SINIFLAR})
        with self.assertRaisesRegex(ValueError, "girdi"):
            meta_dogrula({**self.META, "girdi": "spektrogram"})
        with self.assertRaisesRegex(ValueError, "54"):
            meta_dogrula({**self.META, "ozellik_ort": [0.0] * 6})
        with self.assertRaisesRegex(ValueError, "sıfır"):
            meta_dogrula({**self.META, "ozellik_std": [0.0] + [1.0] * 53})


class MetrikTesti(unittest.TestCase):
    def test_makro_f1_ve_karisiklik(self):
        rapor = sinif_metrikleri([0, 0, 1, 1, 2, 2], [0, 0, 1, 2, 2, 2], 3)
        self.assertAlmostEqual(rapor["dogruluk"], 5 / 6, places=5)
        self.assertEqual(rapor["karisiklik_matrisi"], [[2, 0, 0], [0, 1, 1], [0, 0, 2]])
        self.assertAlmostEqual(rapor["makro_f1"], (1.0 + 2 / 3 + 0.8) / 3, places=5)

    def test_fazladan_vurus_yok_sutunu_ortalamaya_girmez_ama_cezalandirir(self):
        tam = sinif_metrikleri([0, 0, 1, 1], [0, 0, 1, 1], 3)
        eksik = sinif_metrikleri([0, 0, 1, 1], [0, 0, 1, 2], 3)  # 2 = "vuruş yok"
        self.assertEqual(tam["makro_f1"], 1.0)
        self.assertLess(eksik["makro_f1"], 1.0)

    def test_bootstrap_sinirlari(self):
        gercek = [0, 0, 0, 1, 1, 1, 2, 2, 2] * 4
        tahmin = gercek.copy()
        tahmin[0] = 1
        alt, ust = bootstrap_guven_araligi(gercek, tahmin, 3, tekrar=200, tohum=0)
        self.assertLessEqual(alt, ust)
        self.assertGreater(alt, 0.5)

    def test_auroc_ve_gecikme(self):
        self.assertEqual(auroc_hesapla([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertIsNone(auroc_hesapla([0, 0, 0], [0.1, 0.2, 0.3]))
        ozet = gecikme_ozeti([10.0, 10.0, 20.0, 20.0])
        self.assertAlmostEqual(ozet["gecikme_ort_ms"], 15.0)


class AnomaliVeBaslikTesti(unittest.TestCase):
    def test_min_mahalanobis(self):
        rng = np.random.default_rng(7)
        gommeler = np.vstack([rng.normal([0, 0, 0], 0.2, (50, 3)), rng.normal([6, 0, 0], 0.2, (50, 3))])
        kal = MahalanobisAnomali.uydur(gommeler, [0] * 50 + [1] * 50, ["a", "b"])
        anomali = MahalanobisAnomali(kal["sinif_ortalamalari"], kal["ters_kovaryans"], kal["esik"])
        self.assertLess(anomali.skor(np.array([6.05, 0.02, -0.01])), 2.0)
        self.assertGreater(anomali.skor(np.array([3.0, 8.0, -5.0])), 20.0)

    def test_tidl_baslik_kontrolu(self):
        with tempfile.TemporaryDirectory() as gecici:
            dizin = Path(gecici)
            (dizin / "subgraph_0_tidl_net.bin").write_bytes(struct.pack("<I", BEKLENEN_TIDL_BASLIK) + bytes(8))
            self.assertTrue(tidl_baslik_dogrula(dizin)[0])
            (dizin / "subgraph_0_tidl_net.bin").write_bytes(struct.pack("<I", 0xDEADBEEF) + bytes(8))
            self.assertFalse(tidl_baslik_dogrula(dizin)[0])


EGITIM_ARACLARI = all(importlib.util.find_spec(m) is not None for m in ("torch", "sklearn", "onnx", "onnxruntime"))


@unittest.skipUnless(EGITIM_ARACLARI, "torch / scikit-learn / onnx kurulu değil (kartta beklenen durum)")
class UctanUcaTesti(unittest.TestCase):
    def _oturum_yaz(self, yol: Path, rng: np.random.Generator, egitim: int, test: int) -> None:
        with open(yol, "w", encoding="utf-8") as dosya:
            dosya.write(json.dumps({"proje": "f9", "egitim": egitim, "test": test}) + "\n")
            for asama, sayi in (("eğitim", egitim), ("test", test)):
                for _ in range(sayi):
                    for no, sinif in enumerate(SINIFLAR):
                        ham = sentetik_kayit(rng, no, siddet=float(rng.uniform(0.3, 2.0)),
                                             tepe=int(rng.integers(400, 1200)))
                        dosya.write(json.dumps({"asama": asama, "etiket": sinif, "hz": 1136.0,
                                                "ham": np.round(ham, 5).tolist()}) + "\n")

    def test_egitim_onnx_test_seti_degerlendirme(self):
        import iz_egit
        import iz_test_seti
        from calistir import sonucu_dogrula
        from degerlendir import degerlendir

        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            rng = np.random.default_rng(11)
            self._oturum_yaz(kok / "o1.jsonl", rng, egitim=8, test=0)
            self._oturum_yaz(kok / "o2.jsonl", rng, egitim=0, test=4)
            iz_egit.main(["--oturum", str(kok / "o1.jsonl"), "--asama", "eğitim", "--cikti", str(kok / "model"),
                          "--kalibrasyon", str(kok / "kal.npy"), "--epok", "150"])
            meta = json.loads((kok / "model" / "model_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["siniflar"], SINIFLAR)
            self.assertEqual(np.load(kok / "kal.npy").shape[1:], (OZELLIK_SAYISI, 1, 1))

            iz_test_seti.main(["--oturum", str(kok / "o2.jsonl"), "--cikti", str(kok / "test-seti")])
            self.assertEqual(len(list((kok / "test-seti" / "ornekler").glob("*.csv"))), 16)
            self.assertTrue(all(c.isascii() for c in "".join(p.name for p in (kok / "test-seti" / "ornekler").iterdir())))

            sonuc = degerlendir(kok / "test-seti", kok / "model", kok / "cikti" / "sonuc.json",
                                calistirici="auto", isinma_sayisi=1, bootstrap_tekrar=50)
            self.assertGreaterEqual(sonuc["metrik_degeri"], 0.9)
            self.assertEqual(sonuc["ek_metrikler"]["tidl_aktif"], 0.0)  # artifacts yok → CPU
            self.assertEqual(sonucu_dogrula(kok / "cikti" / "sonuc.json")["ornek_sayisi"], 16)


if __name__ == "__main__":
    unittest.main()
