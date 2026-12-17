"""Jürinin kartında değerlendirmeyi düşürebilecek hatalara karşı testler.

- Sınıf sırası her zaman modelin sırasıdır (model_meta.json); test setinde sınıf eksik ya da sırası farklı olabilir.
- model_meta.json olmadan değerlendirme yapılmaz (normalizasyon ve sınıf sırası sessizce kaybolmasın).
- Doğrulanmamış TIDL başlık değeri değerlendirmeyi tek başına düşürmez (varsayılan: uyarı).
- tidl_derle.py TIDL araç yolunu ortam değişkeninden okur.

Takım klasöründen:  python -m unittest discover -s testler -v
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

TAKIM_KOKU = Path(__file__).resolve().parents[1]
REPO_KOKU = TAKIM_KOKU.parents[1]
sys.path.insert(0, str(TAKIM_KOKU / "src"))
sys.path.insert(0, str(TAKIM_KOKU / "training"))
sys.path.insert(0, str(REPO_KOKU / "olcum"))

from cikarim import BEKLENEN_TIDL_BASLIK, baslik_denetimi_uygula  # noqa: E402
from degerlendir import degerlendir  # noqa: E402

MODEL_SINIFLARI = ["dengesiz", "gevsek", "kapali", "normal", "surtunme"]  # sınıf adlarının kendisi önemsiz; sıra önemli


class KusursuzMotor:
    """Her örneğe gerçek sınıfını, MODELİN çıktı sırasına göre %100 olasılıkla verir."""

    aktif_saglayicilar = ["CPUExecutionProvider"]

    def __init__(self, sira: list[str], sinif_sayisi: int = len(MODEL_SINIFLARI)) -> None:
        self.sira = list(sira)
        self.sinif_sayisi = sinif_sayisi

    def calistir(self, spek):
        olasilik = np.zeros(self.sinif_sayisi, dtype=np.float32)
        olasilik[MODEL_SINIFLARI.index(self.sira.pop(0)) % self.sinif_sayisi] = 1.0
        return olasilik, None

    def kapat(self):
        pass


def vuruslu_kayit(rng: np.random.Generator, uzunluk: int = 1590, tepe: int = 700) -> np.ndarray:
    """Durağan kart (z ≈ 1 g, 2 mg gürültü) ve tepe anında sönümlü bir vuruş içeren (uzunluk, 6) kayıt."""
    ham = rng.normal(scale=0.002, size=(uzunluk, 6))
    ham[:, 2] += 1.0
    t = np.arange(uzunluk - tepe)
    sonum = np.exp(-t / 25.0)
    for eksen, genlik in enumerate((0.15, 0.3, 0.9, 20.0, 10.0, 5.0)):
        ham[tepe:, eksen] += genlik * sonum * np.cos(0.4 * (eksen + 1) * t)
    return ham


def test_seti_kur(kok: Path, siniflar_txt: list[str], etiketler: list[tuple[str, str]],
                  vurussuz: set[int] | None = None) -> Path:
    """etiketler: (sinif_adi, csv'deki deger) çiftleri; her biri için vuruşlu bir kayıt yazılır.

    vurussuz: bu sıradaki örnekler vuruş içermez (değerlendirme bunları "vuruş yok" hatası saymalı).
    """
    test_seti = kok / "test-seti"
    (test_seti / "ornekler").mkdir(parents=True)
    (test_seti / "siniflar.txt").write_text("\n".join(siniflar_txt) + "\n", encoding="utf-8")
    rng = np.random.default_rng(0)
    with open(test_seti / "etiketler.csv", "w", newline="", encoding="utf-8") as dosya:
        yazici = csv.writer(dosya)
        yazici.writerow(["dosya_adi", "deger"])
        for no, (sinif, deger) in enumerate(etiketler):
            ad = f"{sinif}_{no:03d}.csv"
            yazici.writerow([ad, deger])
            ham = vuruslu_kayit(rng)
            if vurussuz and no in vurussuz:
                ham = rng.normal(scale=0.002, size=ham.shape) + np.array([0, 0, 1.0, 0, 0, 0])
            with open(test_seti / "ornekler" / ad, "w", newline="", encoding="utf-8") as ornek:
                w = csv.writer(ornek)
                w.writerow(["ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"])
                w.writerows(ham.round(5).tolist())
    return test_seti


def model_dizini_kur(kok: Path, meta: dict | None = None) -> Path:
    dizin = kok / "model"
    dizin.mkdir()
    if meta is not None:
        (dizin / "model_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return dizin


GECERLI_META = {"siniflar": MODEL_SINIFLARI, "girdi": "ozellik54", "ozellik_ort": [0.0] * 54,
                "ozellik_std": [1.0] * 54}


class SinifSirasiTesti(unittest.TestCase):
    def _degerlendir(self, kok, test_seti, model_dizini, sira, **ek):
        return degerlendir(test_seti, model_dizini, kok / "cikti" / "sonuc.json", calistirici="cpu",
                           motor=KusursuzMotor(sira, **ek), isinma_sayisi=0, bootstrap_tekrar=20)

    def test_test_setinde_eksik_sinif_varken_dogru_eslenir(self):
        """Eski hata: 'gevsek' testte yokken sıra kayıyor ve IndexError ile çöküyordu."""
        from calistir import sonucu_dogrula

        test_siniflari = ["dengesiz", "kapali", "normal", "surtunme"]
        etiketler = [(s, s) for s in test_siniflari for _ in range(3)]
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            ts = test_seti_kur(kok, test_siniflari, etiketler)
            md = model_dizini_kur(kok, GECERLI_META)
            sonuc = self._degerlendir(kok, ts, md, [s for s, _ in etiketler])
            self.assertEqual(sonuc["metrik_degeri"], 1.0)
            self.assertEqual(sonucu_dogrula(kok / "cikti" / "sonuc.json")["metrik_degeri"], 1.0)
            rapor = json.loads((kok / "cikti" / "ayrintili_rapor.json").read_text(encoding="utf-8"))
            self.assertEqual(rapor["siniflar"], MODEL_SINIFLARI)
            self.assertTrue(all(t["gercek"] == t["tahmin"] for t in rapor["tahminler"]))

    def test_sayisal_etiket_test_seti_sirasina_gore_eslenir(self):
        """Sayısal etiket siniflar.txt'deki sıradır (test biçimi); modele adıyla eşlenmeli."""
        test_siniflari = ["surtunme", "normal", "dengesiz"]  # bilerek farklı sıra
        etiketler = [(s, str(i)) for i, s in enumerate(test_siniflari) for _ in range(2)]
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            ts = test_seti_kur(kok, test_siniflari, etiketler)
            md = model_dizini_kur(kok, GECERLI_META)
            sonuc = self._degerlendir(kok, ts, md, [s for s, _ in etiketler])
            self.assertEqual(sonuc["metrik_degeri"], 1.0)

    def test_bilinmeyen_ornekler_makro_f1_e_girmez(self):
        etiketler = [("normal", "normal"), ("kapali", "kapali"), ("bilinmeyen", "bilinmeyen")]
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            ts = test_seti_kur(kok, ["kapali", "normal"], etiketler)
            md = model_dizini_kur(kok, GECERLI_META)
            # bilinmeyen örneğe model "normal" der; bu Makro-F1'i bozmamalı
            sonuc = self._degerlendir(kok, ts, md, ["normal", "kapali", "normal"])
            self.assertEqual(sonuc["metrik_degeri"], 1.0)

    def test_modelin_bilmedigi_sinif_reddedilir(self):
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            ts = test_seti_kur(kok, ["normal", "yeni-ariza"], [("normal", "normal")])
            md = model_dizini_kur(kok, GECERLI_META)
            with self.assertRaisesRegex(ValueError, "modelin bilmediği"):
                self._degerlendir(kok, ts, md, ["normal"])

    def test_model_cikti_sayisi_uyusmazsa_hata(self):
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            ts = test_seti_kur(kok, ["normal"], [("normal", "normal")])
            md = model_dizini_kur(kok, GECERLI_META)
            with self.assertRaisesRegex(ValueError, "sınıf çıkarıyor"):
                self._degerlendir(kok, ts, md, ["normal"], sinif_sayisi=4)

    def test_vurusu_bulunamayan_ornek_hata_sayilir(self):
        """Vuruşu bulunamayan örnek atlanmamalı; kendi sınıfının duyarlılığını düşürmeli."""
        etiketler = [("normal", "normal"), ("normal", "normal"), ("kapali", "kapali"), ("kapali", "kapali")]
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            ts = test_seti_kur(kok, ["kapali", "normal"], etiketler, vurussuz={1})
            md = model_dizini_kur(kok, GECERLI_META)
            sonuc = self._degerlendir(kok, ts, md, ["normal", "kapali", "kapali"])
            self.assertEqual(sonuc["ek_metrikler"]["vurus_bulunamayan"], 1.0)
            self.assertLess(sonuc["metrik_degeri"], 1.0)
            rapor = json.loads((kok / "cikti" / "ayrintili_rapor.json").read_text(encoding="utf-8"))
            self.assertEqual(rapor["tahminler"][1]["tahmin"], "vuruş yok")


class ModelMetaTesti(unittest.TestCase):
    def test_model_meta_yoksa_acik_hata(self):
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            ts = test_seti_kur(kok, ["normal"], [("normal", "normal")])
            md = model_dizini_kur(kok, meta=None)
            with self.assertRaisesRegex(FileNotFoundError, "model_meta.json"):
                degerlendir(ts, md, kok / "sonuc.json", motor=KusursuzMotor(["normal"]), isinma_sayisi=0)

    def test_model_meta_eksik_alan_hata(self):
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            ts = test_seti_kur(kok, ["normal"], [("normal", "normal")])
            md = model_dizini_kur(kok, {"siniflar": MODEL_SINIFLARI})
            with self.assertRaisesRegex(ValueError, "ozellik_ort"):
                degerlendir(ts, md, kok / "sonuc.json", motor=KusursuzMotor(["normal"]), isinma_sayisi=0)


class BaslikDenetimiTesti(unittest.TestCase):
    def _yanlis_baslikli_dizin(self, kok: Path) -> Path:
        (kok / "subgraph_0_tidl_net.bin").write_bytes(struct.pack("<I", 0xDEADBEEF) + bytes(8))
        return kok

    def test_varsayilan_uyar_modu_dusurmez(self):
        with tempfile.TemporaryDirectory() as gecici:
            dizin = self._yanlis_baslikli_dizin(Path(gecici))
            hata_akisi = io.StringIO()
            with contextlib.redirect_stderr(hata_akisi):
                durum = baslik_denetimi_uygula(dizin)
            self.assertFalse(durum["dogrulandi"])
            self.assertIn("UYARI", hata_akisi.getvalue())

    def test_kati_mod_hata_verir(self):
        with tempfile.TemporaryDirectory() as gecici:
            dizin = self._yanlis_baslikli_dizin(Path(gecici))
            with self.assertRaises(RuntimeError):
                baslik_denetimi_uygula(dizin, "kati")

    def test_dogru_baslik_ve_kapali_mod(self):
        with tempfile.TemporaryDirectory() as gecici:
            dizin = Path(gecici)
            (dizin / "subgraph_0_tidl_net.bin").write_bytes(struct.pack("<I", BEKLENEN_TIDL_BASLIK) + bytes(8))
            self.assertTrue(baslik_denetimi_uygula(dizin, "kati")["dogrulandi"])
            self.assertIsNone(baslik_denetimi_uygula(dizin, "kapali"))
            with self.assertRaises(ValueError):
                baslik_denetimi_uygula(dizin, "bilmem")


class TidlDerleTesti(unittest.TestCase):
    def test_arac_yolu_ortam_degiskeninden_okunur(self):
        import tidl_derle

        with mock.patch.dict(os.environ, {"TIDL_TOOLS_PATH": "/opt/tidl_tools"}):
            ayarlar = tidl_derle.arguman_al(["--model", "m.onnx", "--kalibrasyon", "k.npy", "--cikti", "a"])
        self.assertEqual(ayarlar.tidl_tools_path, "/opt/tidl_tools")

    def test_arac_yolu_yoksa_acik_hata(self):
        import tidl_derle

        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            (kok / "m.onnx").write_bytes(b"x")
            np.save(kok / "k.npy", np.zeros((1, 54, 1, 1), dtype=np.float32))
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("TIDL_TOOLS_PATH", None)
                ayarlar = tidl_derle.arguman_al(["--model", str(kok / "m.onnx"), "--kalibrasyon",
                                                 str(kok / "k.npy"), "--cikti", str(kok / "a")])
            with self.assertRaisesRegex(SystemExit, "TIDL_TOOLS_PATH"):
                tidl_derle.derle(ayarlar)


if __name__ == "__main__":
    unittest.main()
