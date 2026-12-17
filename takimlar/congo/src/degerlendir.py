#!/usr/bin/env python3
"""İZ: test-seti/ üzerinde modeli değerlendirir ve olcum/calistir.py biçiminde sonuc.json yazar.

Her test örneği vuruşu içeren ham kayıttır (CSV, 6 eksen). Değerlendirme vuruşu kendisi bulur (src/iz), özellikleri
çıkarır ve modeli çalıştırır; vuruşu bulunamayan örnek "vuruş yok" tahmini olarak HATA sayılır, atlanmaz.

Kullanım:
    python3 src/degerlendir.py \
        --test-seti "$TEST_SETI" \
        --model-dizini "$TAKIM_DIZINI/model" \
        --cikti "$CIKTI_DIZINI/sonuc.json" \
        --calistirici auto      # model/artifacts varsa TIDL (zorunlu), yoksa CPU
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cikarim import CikarimMotoru, MahalanobisAnomali  # noqa: E402
from metrikler import auroc_hesapla, bootstrap_guven_araligi, gecikme_ozeti, sinif_metrikleri  # noqa: E402
from iz import VurusYok, csv_oku, meta_dogrula, model_girdisi  # noqa: E402

VURUS_YOK = "vuruş yok"

BILINMEYEN_ETIKETLER = {"bilinmeyen", "anomali", "unknown", "-1"}


def siniflari_oku(yol: Path) -> list[str]:
    if not yol.is_file():
        raise FileNotFoundError(f"siniflar.txt bulunamadı: {yol}")
    siniflar = [s.strip() for s in yol.read_text(encoding="utf-8").splitlines() if s.strip() and not s.startswith("#")]
    if not siniflar:
        raise ValueError(f"siniflar.txt boş: {yol}")
    return siniflar


def model_meta_oku(model_dizini: Path) -> dict:
    """model_meta.json zorunludur: modelin çıktı sınıf sırası ve eğitimdeki normalizasyon buradadır.

    Bu dosya olmadan değerlendirme yapılırsa normalizasyon atlanır ve sınıf numaraları yanlış
    eşlenir; sonuç sessizce yanlış çıkar. Bu yüzden eksikse açık hata verilir.
    """
    yol = model_dizini / "model_meta.json"
    if not yol.is_file():
        raise FileNotFoundError(
            f"model_meta.json bulunamadı: {yol}. Sınıf sırası ve normalizasyon bilgisi olmadan model "
            "değerlendirilemez; dosyayı training/iz_egit.py üretir, model.onnx ile birlikte model/ altına koyun."
        )
    meta = json.loads(yol.read_text(encoding="utf-8"))
    try:
        meta_dogrula(meta)
    except ValueError as hata:
        raise ValueError(f"{hata} ({yol})") from None
    return meta


def calistirici_sec(istenen: str, model_dizini: Path) -> str:
    """'auto': model/artifacts klasörü varsa TIDL (TIDL açılamazsa açık hata), yoksa CPU."""
    if istenen != "auto":
        return istenen
    return "tidl" if (model_dizini / "artifacts").is_dir() else "cpu"


def etiketleri_oku(
    test_seti: Path,
    test_siniflari: list[str],
    model_siniflari: list[str],
) -> list[tuple[Path, int | None, str]]:
    """etiketler.csv satırlarını (csv_yolu, model_sinif_id | None, etiket_metni) olarak döndürür.

    Sınıf numarası her zaman **modelin çıktı sırasına** göredir (model_meta.json). Test setindeki
    `siniflar.txt` yalnızca test setinin kendi listesidir; sırası modelinkinden farklı olabilir ya da
    bazı sınıfları içermeyebilir. Etiketler sınıf adıyla eşlenir.
    `model_sinif_id is None` → eğitimde görülmemiş `bilinmeyen` anomali örneği (AUROC için).
    """
    etiket_dosyasi = test_seti / "etiketler.csv"
    if not etiket_dosyasi.is_file():
        raise FileNotFoundError(f"etiketler.csv bulunamadı: {etiket_dosyasi}")

    ad_to_id = {ad: i for i, ad in enumerate(model_siniflari)}
    bilinmeyen_siniflar = sorted(set(test_siniflari) - set(model_siniflari))
    if bilinmeyen_siniflar:
        raise ValueError(
            f"siniflar.txt modelin bilmediği sınıf(lar) içeriyor: {bilinmeyen_siniflar} "
            f"(model sınıfları: {model_siniflari}). Eğitimde olmayan arızalar 'bilinmeyen' etiketiyle yazılmalı."
        )
    ornekler_dizini = test_seti / "ornekler"
    kayitlar: list[tuple[Path, int | None, str]] = []

    with open(etiket_dosyasi, encoding="utf-8", newline="") as dosya:
        okuyucu = csv.DictReader(dosya)
        if not okuyucu.fieldnames or "dosya_adi" not in okuyucu.fieldnames or "deger" not in okuyucu.fieldnames:
            raise ValueError("etiketler.csv başlığı 'dosya_adi,deger' sütunlarını içermeli")
        for satir in okuyucu:
            dosya_adi = satir["dosya_adi"].strip()
            ham_deger = satir["deger"].strip()
            if not dosya_adi:
                continue
            yol = (ornekler_dizini / dosya_adi) if ornekler_dizini.is_dir() else (test_seti / dosya_adi)
            if not yol.is_file():
                raise FileNotFoundError(f"etiketler.csv içindeki örnek bulunamadı: {yol}")

            if ham_deger.lower() in BILINMEYEN_ETIKETLER:
                kayitlar.append((yol, None, "bilinmeyen"))
                continue
            if ham_deger in ad_to_id:
                ad = ham_deger
            else:
                # Sayısal etiket, test setinin kendi siniflar.txt sırasına göredir; ada çevrilip modele eşlenir.
                try:
                    test_no = int(ham_deger)
                except ValueError as hata:
                    raise ValueError(f"Bilinmeyen etiket değeri: {ham_deger!r} ({dosya_adi})") from hata
                if not 0 <= test_no < len(test_siniflari):
                    raise ValueError(f"Sınıf numarası siniflar.txt aralığı dışında ({test_no}): {dosya_adi}")
                ad = test_siniflari[test_no]
            kayitlar.append((yol, ad_to_id[ad], ad))

    if not kayitlar:
        raise ValueError(f"etiketler.csv içinde değerlendirilecek örnek yok: {etiket_dosyasi}")
    return kayitlar


def degerlendir(
    test_seti: Path,
    model_dizini: Path,
    cikti_yolu: Path,
    calistirici: str = "auto",
    motor=None,
    isinma_sayisi: int = 5,
    bootstrap_tekrar: int = 1000,
    baslik_denetimi: str = "uyar",
) -> dict:
    """Test setini değerlendirir, sonuc.json ve ayrintili_rapor.json dosyalarını yazar."""
    meta = model_meta_oku(model_dizini)
    siniflar = list(meta["siniflar"])  # modelin çıktı sırası: tahmin numaraları buna göredir
    calistirici = calistirici_sec(calistirici, model_dizini)
    test_siniflari = siniflari_oku(test_seti / "siniflar.txt")
    kayitlar = etiketleri_oku(test_seti, test_siniflari, siniflar)

    kalibrasyon_yolu = model_dizini / "anomali_kalibrasyon.json"
    anomali = MahalanobisAnomali.dosyadan_yukle(kalibrasyon_yolu) if kalibrasyon_yolu.is_file() else None

    kendi_motoru = motor is None
    if kendi_motoru:
        motor = CikarimMotoru(
            model_yolu=model_dizini / "model.onnx",
            calistirici=calistirici,
            artifacts_dizini=model_dizini / "artifacts",
            baslik_denetimi=baslik_denetimi,
        )

    cikarim_sureleri_ms: list[float] = []
    uc_uca_sureleri_ms: list[float] = []
    gercek_bilinen: list[int] = []
    tahmin_bilinen: list[int] = []
    anomali_etiketleri: list[int] = []
    anomali_skorlari: list[float] = []
    tahmin_satirlari: list[dict] = []
    vurus_bulunamayan = 0
    yok_id = len(siniflar)  # "vuruş yok" tahmini: modelin sınıflarının dışında, hata olarak sayılır

    try:
        # Isınma turları (ilk çağrı bellek/önbellek başlatma etkisini ölçümden ayırır)
        ilk_girdi = None
        for yol, _, _ in kayitlar:
            try:
                ilk_girdi = model_girdisi(csv_oku(yol), meta)
                break
            except VurusYok:
                continue
        for _ in range(max(isinma_sayisi, 0) if ilk_girdi is not None else 0):
            motor.calistir(ilk_girdi)

        for yol, sinif_id, etiket_metni in kayitlar:
            ham = csv_oku(yol)

            t_uc_bas = time.perf_counter()
            try:
                girdi = model_girdisi(ham, meta)
            except VurusYok as hata:
                vurus_bulunamayan += 1
                if sinif_id is not None:
                    gercek_bilinen.append(sinif_id)
                    tahmin_bilinen.append(yok_id)
                tahmin_satirlari.append({"dosya": yol.name, "gercek": etiket_metni, "tahmin": VURUS_YOK,
                                         "guven": None, "anomali_skoru": None, "cikarim_ms": None,
                                         "not": str(hata)})
                continue

            t_cik_bas = time.perf_counter()
            olasiliklar, gomme = motor.calistir(girdi)
            t_cik_son = time.perf_counter()

            anomali_skoru = anomali.skor(gomme) if (anomali is not None and gomme is not None) else None
            t_uc_son = time.perf_counter()

            if len(olasiliklar) != len(siniflar):
                raise ValueError(
                    f"Model {len(olasiliklar)} sınıf çıkarıyor, model_meta.json {len(siniflar)} sınıf diyor; "
                    "model.onnx ile model_meta.json aynı eğitimden gelmeli."
                )

            cikarim_ms = (t_cik_son - t_cik_bas) * 1000.0
            uc_uca_ms = (t_uc_son - t_uc_bas) * 1000.0
            cikarim_sureleri_ms.append(cikarim_ms)
            uc_uca_sureleri_ms.append(uc_uca_ms)

            tahmin_id = int(np.argmax(olasiliklar))
            if sinif_id is not None:
                gercek_bilinen.append(sinif_id)
                tahmin_bilinen.append(tahmin_id)

            if anomali_skoru is not None:
                anomali_etiketleri.append(1 if sinif_id is None else 0)
                anomali_skorlari.append(anomali_skoru)

            tahmin_satirlari.append({
                "dosya": yol.name,
                "gercek": etiket_metni,
                "tahmin": siniflar[tahmin_id],
                "guven": round(float(olasiliklar[tahmin_id]), 6),
                "anomali_skoru": round(anomali_skoru, 6) if anomali_skoru is not None else None,
                "cikarim_ms": round(cikarim_ms, 4),
            })
    finally:
        if kendi_motoru:
            motor.kapat()

    if not gercek_bilinen:
        raise ValueError("Test setinde bilinen sınıflara ait hiç örnek bulunamadı")
    if not cikarim_sureleri_ms:
        raise ValueError("Test setindeki hiçbir örnekte vuruş bulunamadı")

    # "vuruş yok" fazladan bir sütun olarak eklenir: o sınıfta gerçek örnek olmadığı için Makro-F1 ortalamasına
    # girmez, ama vuruşu bulunamayan örnek kendi sınıfının duyarlılığını düşürür (hata sayılır).
    sinif_raporu = sinif_metrikleri(gercek_bilinen, tahmin_bilinen, len(siniflar) + 1)
    ga_alt, ga_ust = bootstrap_guven_araligi(
        gercek_bilinen, tahmin_bilinen, len(siniflar) + 1, tekrar=bootstrap_tekrar
    )
    gecikme = gecikme_ozeti(cikarim_sureleri_ms)
    uc_uca = gecikme_ozeti(uc_uca_sureleri_ms)
    auroc = auroc_hesapla(anomali_etiketleri, anomali_skorlari)

    ek_metrikler: dict[str, float] = {
        "dogruluk": sinif_raporu["dogruluk"],
        "makro_f1_ga_alt": ga_alt,
        "makro_f1_ga_ust": ga_ust,
        "uc_uca_gecikme_ort_ms": uc_uca["gecikme_ort_ms"],
        "uc_uca_fps": uc_uca["fps"],
        "bilinen_ornek_sayisi": float(len(gercek_bilinen)),
        "vurus_bulunamayan": float(vurus_bulunamayan),
        "tidl_aktif": 1.0 if "TIDLExecutionProvider" in getattr(motor, "aktif_saglayicilar", []) else 0.0,
    }
    if auroc is not None:
        ek_metrikler["bilinmeyen_auroc"] = auroc
        ek_metrikler["bilinmeyen_ornek_sayisi"] = float(sum(anomali_etiketleri))

    sonuc = {
        "metrik_adi": "Makro-F1",
        "metrik_degeri": sinif_raporu["makro_f1"],
        "fps": gecikme["fps"],
        "gecikme_ort_ms": gecikme["gecikme_ort_ms"],
        "gecikme_p95_ms": gecikme["gecikme_p95_ms"],
        "ornek_sayisi": len(kayitlar),
        "ek_metrikler": ek_metrikler,
    }

    cikti_yolu.parent.mkdir(parents=True, exist_ok=True)
    cikti_yolu.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ayrinti = {
        "calistirici": calistirici,
        "aktif_saglayicilar": getattr(motor, "aktif_saglayicilar", [calistirici]),
        "tidl_baslik": getattr(motor, "baslik_durumu", None),
        "siniflar": siniflar,
        "karisiklik_sutunlari": siniflar + [VURUS_YOK],
        "test_siniflari": test_siniflari,
        "makro_f1_notu": "Makro-F1, test setinde örneği bulunan bilinen sınıfların F1 ortalamasıdır; "
                         "'bilinmeyen' örnekler yalnızca AUROC'a girer.",
        "sinif_raporu": sinif_raporu,
        "bilinmeyen_auroc": auroc,
        "sonuc": sonuc,
        "tahminler": tahmin_satirlari,
    }
    (cikti_yolu.parent / "ayrintili_rapor.json").write_text(
        json.dumps(ayrinti, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return sonuc


def arguman_al(argv: list[str] | None = None) -> argparse.Namespace:
    a = argparse.ArgumentParser(description="Test seti değerlendirme betiği (sonuc.json üretir).")
    a.add_argument("--test-seti", type=Path, required=True, help="test-seti/ klasörü")
    a.add_argument("--model-dizini", type=Path, default=Path("model"), help="model.onnx ve artifacts/ klasörü")
    a.add_argument("--cikti", type=Path, required=True, help="yazılacak sonuc.json yolu")
    a.add_argument("--calistirici", choices=["auto", "tidl", "cpu"], default="auto",
                   help="çıkarım motoru: auto (varsayılan; model/artifacts varsa TIDL zorunlu, yoksa CPU), tidl, cpu")
    a.add_argument("--isinma", type=int, default=5, help="ısınma turu sayısı")
    a.add_argument("--bootstrap", type=int, default=1000, help="güven aralığı bootstrap tekrarı")
    a.add_argument("--baslik-denetimi", choices=["uyar", "kati", "kapali"], default="uyar",
                   help="TIDL başlık (0x20250429) denetimi: uyar (varsayılan), kati ya da kapali")
    return a.parse_args(argv)


def main() -> int:
    ayarlar = arguman_al()
    sonuc = degerlendir(
        test_seti=ayarlar.test_seti,
        model_dizini=ayarlar.model_dizini,
        cikti_yolu=ayarlar.cikti,
        calistirici=ayarlar.calistirici,
        isinma_sayisi=ayarlar.isinma,
        bootstrap_tekrar=ayarlar.bootstrap,
        baslik_denetimi=ayarlar.baslik_denetimi,
    )
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
