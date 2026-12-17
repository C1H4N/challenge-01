"""ONNX Runtime (TIDL / CPU) çıkarım motoru ve Mahalanobis bilinmeyen anomali skoru.

Tuzak korumaları (forum ve dokümantasyon bulgularına göre):
1. `calistirici="tidl"` seçildiğinde `TIDLExecutionProvider` listede yoksa sessizce CPU'ya
   düşmek yerine açık hata verir (`sudo` ortam değişkeni silinme tuzağını yakalar).
2. `artifacts/subgraph_0_tidl_net.bin` ilk 4 baytının SDK 11.0 başlığı (`0x20250429`) olup
   olmadığına bakar. Bu değer forumdaki bir topluluk yazısından gelir ve kartta doğrulanmamıştır;
   bu yüzden varsayılan olarak yalnızca UYARI verir. Asıl güvence, oturumun gerçekten
   `TIDLExecutionProvider` ile açılmasıdır (aşağıda zorunlu denetlenir).
3. Oturum kapanırken `self.oturum = None; gc.collect()` ile DDR bellek sızıntısını önler.
"""

from __future__ import annotations

import gc
import json
import struct
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

BEKLENEN_TIDL_BASLIK = 0x20250429


def softmax(logitler: np.ndarray) -> np.ndarray:
    """Sayısal olarak kararlı softmax (son eksen üzerinde)."""
    kaydirilmis = logitler - np.max(logitler, axis=-1, keepdims=True)
    ustel = np.exp(kaydirilmis)
    return ustel / np.sum(ustel, axis=-1, keepdims=True)


def tidl_baslik_dogrula(artifacts_dizini: Path) -> tuple[bool, str]:
    """Derlenmiş TIDL ağ dosyasının ilk 4 baytını denetler (SDK 11.0 → 0x20250429)."""
    adaylar = sorted(artifacts_dizini.glob("*tidl_net*.bin"))
    if not adaylar:
        return False, f"{artifacts_dizini} altında *tidl_net*.bin bulunamadı"
    dosya = adaylar[0]
    baslik = dosya.read_bytes()[:4]
    if len(baslik) < 4:
        return False, f"{dosya.name} 4 bayttan kısa"
    le_deger = struct.unpack("<I", baslik)[0]
    be_deger = struct.unpack(">I", baslik)[0]
    if BEKLENEN_TIDL_BASLIK in (le_deger, be_deger):
        return True, f"{dosya.name} başlık 0x{BEKLENEN_TIDL_BASLIK:08X} doğrulandı"
    return (
        False,
        f"{dosya.name} başlığı 0x{le_deger:08X} (LE) / 0x{be_deger:08X} (BE); "
        f"beklenen 0x{BEKLENEN_TIDL_BASLIK:08X} (edgeai-tidl-tools 11_00_06_00 + "
        "c7x_firmware_version=11_00_00_00 ile derleyin)",
    )


BASLIK_DENETIM_MODLARI = ("uyar", "kati", "kapali")


def baslik_denetimi_uygula(artifacts_dizini: Path, mod: str = "uyar") -> dict | None:
    """TIDL başlık denetimini seçilen moda göre uygular.

    - "uyar" (varsayılan): uyuşmazlıkta stderr'e uyarı yazar, devam eder.
    - "kati": uyuşmazlıkta RuntimeError (yalnızca başlık değeri kartta doğrulandıktan sonra kullanın).
    - "kapali": denetim yapılmaz.
    Sonucu {"dogrulandi": bool, "mesaj": str} olarak döndürür (raporlama için); kapalıysa None.
    """
    if mod not in BASLIK_DENETIM_MODLARI:
        raise ValueError(f"baslik_denetimi {BASLIK_DENETIM_MODLARI} değerlerinden biri olmalı, gelen: {mod!r}")
    if mod == "kapali":
        return None
    ok, mesaj = tidl_baslik_dogrula(artifacts_dizini)
    if not ok:
        if mod == "kati":
            raise RuntimeError(f"TIDL artifact doğrulaması başarısız: {mesaj}")
        print(f"UYARI: TIDL başlık denetimi: {mesaj}. Oturumun TIDL ile açılıp açılmadığı ayrıca denetleniyor.",
              file=sys.stderr)
    return {"dogrulandi": ok, "mesaj": mesaj}


class MahalanobisAnomali:
    """Bilinen tüm sınıflara minimum Mahalanobis uzaklığı ile bilinmeyen anomali skoru.

    Skor = min_c sqrt((z - mu_c)^T Sigma^-1 (z - mu_c))
    - Bilinen herhangi bir sınıfa (ör. normal, dengesiz, kapali) ait örnek kendi merkezine
      yakın olacağından düşük skor alır.
    - Eğitimde hiç görülmemiş bir arıza/olay tüm bilinen merkezlere uzak düşer ve yüksek
      anomali skoru üretir.
    """

    def __init__(
        self,
        sinif_ortalamalari: dict[str, Sequence[float]],
        ters_kovaryans: Sequence[Sequence[float]],
        esik: float | None = None,
    ) -> None:
        if not sinif_ortalamalari:
            raise ValueError("En az bir sınıf ortalaması gerekli")
        self.sinif_adlari = sorted(sinif_ortalamalari.keys())
        self.ortalamalar = np.asarray(
            [sinif_ortalamalari[ad] for ad in self.sinif_adlari], dtype=np.float64
        )  # (C, D)
        self.ters_kovaryans = np.asarray(ters_kovaryans, dtype=np.float64)  # (D, D)
        self.esik = esik

    @classmethod
    def dosyadan_yukle(cls, yol: Path) -> MahalanobisAnomali:
        veri = json.loads(yol.read_text(encoding="utf-8"))
        return cls(
            sinif_ortalamalari=veri["sinif_ortalamalari"],
            ters_kovaryans=veri["ters_kovaryans"],
            esik=veri.get("esik"),
        )

    @classmethod
    def uydur(
        cls,
        gommeler: np.ndarray,
        etiketler: Sequence[int],
        sinif_adlari: Sequence[str],
        duzenlestirme: float = 1e-2,
        esik_yuzdelik: float = 95.0,
    ) -> dict:
        """Eğitim/doğrulama gömmelerinden ortak kovaryans ve sınıf merkezlerini hesaplar."""
        z = np.asarray(gommeler, dtype=np.float64)
        y = np.asarray(etiketler, dtype=np.int64)
        d = z.shape[1]

        ortalamalar: dict[str, list[float]] = {}
        merkezlenmis = []
        for idx, ad in enumerate(sinif_adlari):
            parca = z[y == idx]
            if len(parca) == 0:
                continue
            mu = parca.mean(axis=0)
            ortalamalar[ad] = mu.tolist()
            merkezlenmis.append(parca - mu)

        if not merkezlenmis:
            raise ValueError("Kalibrasyon için geçerli sınıf örneği bulunamadı")

        fark = np.concatenate(merkezlenmis, axis=0)
        kov = (fark.T @ fark) / max(len(fark) - len(ortalamalar), 1)
        kov_duzenli = kov + duzenlestirme * np.eye(d, dtype=np.float64)
        ters_kov = np.linalg.pinv(kov_duzenli)

        gecici = cls(ortalamalar, ters_kov)
        skorlar = [gecici.skor(vektor) for vektor in z]
        esik = float(np.percentile(skorlar, esik_yuzdelik))
        return {
            "yontem": "min_mahalanobis",
            "duzenlestirme": duzenlestirme,
            "esik_yuzdelik": esik_yuzdelik,
            "esik": round(esik, 6),
            "sinif_ortalamalari": ortalamalar,
            "ters_kovaryans": ters_kov.tolist(),
        }

    def skor(self, gomme: np.ndarray) -> float:
        z = np.asarray(gomme, dtype=np.float64).reshape(-1)
        fark = self.ortalamalar - z[None, :]  # (C, D)
        uzaklik_kare = np.einsum("ci,ij,cj->c", fark, self.ters_kovaryans, fark)
        en_kucuk = float(np.min(np.maximum(uzaklik_kare, 0.0)))
        return float(np.sqrt(en_kucuk))


class CikarimMotoru:
    """ONNX Runtime oturumu: TIDL hızlandırıcısı ya da CPU üzerinde çıkarım yapar."""

    def __init__(
        self,
        model_yolu: Path,
        calistirici: str = "tidl",
        artifacts_dizini: Path | None = None,
        baslik_denetimi: str = "uyar",
    ) -> None:
        if calistirici not in ("tidl", "cpu"):
            raise ValueError(f"calistirici 'tidl' ya da 'cpu' olmalı, gelen: {calistirici!r}")
        if not model_yolu.is_file():
            raise FileNotFoundError(f"Model dosyası bulunamadı: {model_yolu}")

        import onnxruntime as ort

        self.model_yolu = model_yolu
        self.calistirici = calistirici
        self.artifacts_dizini = artifacts_dizini or (model_yolu.parent / "artifacts")
        self.baslik_durumu: dict | None = None
        mevcut = ort.get_available_providers()

        if calistirici == "tidl":
            if "TIDLExecutionProvider" not in mevcut:
                raise RuntimeError(
                    f"TIDLExecutionProvider bulunamadı (mevcut: {mevcut}). "
                    "Kartta `/opt/t3-edgeai-env` yüklü ve root yetkisiyle çalışılmalı; "
                    "`onnxruntime` pip paketi sistem sürümünü ezmemiş olmalı."
                )
            if not self.artifacts_dizini.is_dir():
                raise FileNotFoundError(
                    f"TIDL derleme klasörü bulunamadı: {self.artifacts_dizini}. "
                    "Modeli önce `training/tidl_derle.py` ile derleyin."
                )
            self.baslik_durumu = baslik_denetimi_uygula(self.artifacts_dizini, baslik_denetimi)

            saglayicilar = ["TIDLExecutionProvider", "CPUExecutionProvider"]
            secenekler = [
                {
                    "artifacts_folder": str(self.artifacts_dizini),
                    "platform": "J7",
                    "version": "11.0",
                },
                {},
            ]
            self.oturum = ort.InferenceSession(
                str(model_yolu), providers=saglayicilar, provider_options=secenekler
            )
            if "TIDLExecutionProvider" not in self.oturum.get_providers():
                self.kapat()
                raise RuntimeError(
                    f"Oturum TIDLExecutionProvider ile açılamadı; aktif: {self.oturum.get_providers()}"
                )
        else:
            self.oturum = ort.InferenceSession(str(model_yolu), providers=["CPUExecutionProvider"])

        self.girdi_adi = self.oturum.get_inputs()[0].name
        self.cikti_adlari = [c.name for c in self.oturum.get_outputs()]
        self.aktif_saglayicilar = list(self.oturum.get_providers())

    def calistir(self, spektrogram: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Model girdisi (İZ: (1, 54, 1, 1) ölçeklenmiş özellik) için (olasiliklar, gomme) döndürür."""
        girdi = np.asarray(spektrogram, dtype=np.float32)
        if girdi.ndim == 3:
            girdi = girdi[None, ...]
        ciktilar = self.oturum.run(self.cikti_adlari, {self.girdi_adi: girdi})
        logitler = np.asarray(ciktilar[0], dtype=np.float32).reshape(-1)
        olasiliklar = softmax(logitler)
        gomme = np.asarray(ciktilar[1], dtype=np.float32).reshape(-1) if len(ciktilar) > 1 else None
        return olasiliklar, gomme

    def kapat(self) -> None:
        """DDR bellek sızıntısını önlemek için oturumu açıkça serbest bırakır."""
        if getattr(self, "oturum", None) is not None:
            self.oturum = None
            gc.collect()

    def __enter__(self) -> CikarimMotoru:
        return self

    def __exit__(self, *_) -> None:
        self.kapat()
