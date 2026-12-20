"""Canlı uygulamanın vuruş algılayıcısı: test setindeki kayıtlar art arda oynatılınca her vuruş bir kez bulunmalı."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

TAKIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TAKIM / "src"))

import canli  # noqa: E402
from iz import model_girdisi  # noqa: E402


class CanliAlgilayiciTesti(unittest.TestCase):
    def test_halka_tampon_sirayi_korur(self):
        t = canli.HalkaTampon(5)
        t.ekle(np.arange(18, dtype=float).reshape(3, 6))
        t.ekle(np.arange(18, 42, dtype=float).reshape(4, 6))
        self.assertEqual(t.toplam, 7)
        np.testing.assert_array_equal(t.aralik(3, 7)[:, 0], [18, 24, 30, 36])
        self.assertEqual(len(t.aralik(0, 7)), 5)

    def test_sessizlikte_vurus_yok(self):
        algi = canli.Algilayici(1136.0)
        rng = np.random.default_rng(1)
        for _ in range(100):
            self.assertIsNone(algi.besle(np.array([0, 0, 1, 0, 0, 0]) + rng.normal(0, 0.002, (32, 6))))

    def test_tek_ornek_tetiklemez_blok_sinirindaki_vurus_algilanir(self):
        algi = canli.Algilayici(1000.0)
        x = np.zeros((1792, 6))
        x[1100, 0] = 0.03
        x[1279:1281, 0] = [0.12, 0.08]
        olaylar = []
        for i in range(0, len(x), 32):
            if algi.besle(x[i:i + 32]) is not None:
                olaylar.append(algi.son_tepe)
        self.assertEqual(olaylar, [1279])

    def test_yanki_eski_tepeyi_iki_kez_saymaz(self):
        algi = canli.Algilayici(1000.0)
        x = np.zeros((2560, 6))
        x[1120:1122, 0] = [0.18, 0.12]
        x[1570:1572, 0] = [0.04, 0.03]
        x[2160:2162, 0] = [0.14, 0.09]
        olaylar = []
        for i in range(0, len(x), 32):
            if algi.besle(x[i:i + 32]) is not None:
                olaylar.append(algi.son_tepe)
        self.assertEqual(olaylar, [1120, 2160])

    def test_test_seti_oynatmasinda_her_vurus_bir_kez(self):
        meta = json.loads((TAKIM / "model" / "model_meta.json").read_text(encoding="utf-8"))
        algi = canli.Algilayici(1136.0)
        bulunan = 0
        etiketler = (TAKIM / "test-seti" / "etiketler.csv").read_text(encoding="utf-8").strip().splitlines()[1:]
        for blok, _ in canli.kayitlari_oynat(TAKIM / "test-seti", 1136.0, hizli=True):
            parca = algi.besle(blok)
            if parca is not None:
                bulunan += 1
                self.assertEqual(model_girdisi(parca, meta).shape, (1, 54, 1, 1))
        self.assertEqual(bulunan, len(etiketler))


if __name__ == "__main__":
    unittest.main()
