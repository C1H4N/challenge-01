"""İZ canlı uygulaması: kartın IMU'sunu sürekli dinler, masaya vurulan bölgeyi kartta bulur ve komuta çevirir.

Akış: FIFO'dan ≈1136 Hz ham ivme + jiroskop → halka tampon → eşik aşımıyla vuruş anı → vuruşu içeren ≈1 sn'lik
parça → iz.model_girdisi (vuruş penceresi + 54 özellik + ölçekleme) → TIDL (C7x) ya da CPU → güven eşiği → komut.

Kart üzerinde (root; TIDL için /opt/t3-edgeai-env yüklenmiş olmalı):
    sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py'
Panel kartta 127.0.0.1:8765'te açılır; bilgisayardan görmek için:
    ssh -L 8765:127.0.0.1:8765 kullanici@kart   →   http://127.0.0.1:8765
Bilgisayarda sensörsüz deneme (test setindeki kayıtları art arda oynatır, CPU ile):
    python src/canli.py --tekrar test-seti --calistirici cpu --hizli
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(BURASI))

from iz import meta_dogrula, model_girdisi  # noqa: E402
from iz.vurus import EN_DUSUK_TEPE_G, GURULTU_KATI, VurusYok, csv_oku, vurus_penceresi  # noqa: E402

TAKIM = BURASI.parent
ONCE_S = 0.8          # algılama anından önce parçaya alınan süre (taban çizgisi için)
SONRA_ORNEK = 200     # algılamadan sonra beklenen örnek (≈176 ms); vuruş penceresi 128 örnek
SUSMA_S = 0.35        # bir vuruştan sonra yeni vuruş aranmayan süre (yankı tek vuruş sayılsın)
TAMPON_S = 3.0
TABAN_S = 1.0         # taban çizgisi ve gürültü bu kadar geçmişten hesaplanır
KOMUTLAR = {"sol-üst": "Işık", "sağ-üst": "Müzik", "sol-alt": "Fan", "sağ-alt": "Kapı"}


class HalkaTampon:
    """(N, 6) örnekleri mutlak sırayla tutar; son N örneğe sırayla erişilir."""

    def __init__(self, uzunluk: int) -> None:
        self.n = uzunluk
        self.veri = np.zeros((uzunluk, 6), dtype=np.float64)
        self.toplam = 0

    def ekle(self, blok: np.ndarray) -> None:
        blok = blok[-self.n:]
        self.veri[(self.toplam + np.arange(len(blok))) % self.n] = blok
        self.toplam += len(blok)

    def aralik(self, bas: int, son: int) -> np.ndarray:
        bas = max(bas, self.toplam - self.n, 0)
        son = min(son, self.toplam)
        return self.veri[np.arange(bas, son) % self.n]


class Algilayici:
    """Sürekli akıştan vuruş anlarını bulur ve vuruşu içeren parçayı verir."""

    def __init__(self, hz: float) -> None:
        self.hz = hz
        self.tampon = HalkaTampon(int(hz * TAMPON_S))
        self.taban = np.zeros(3)
        self.esik = 1.0
        self.son_taban = -10**9
        self.bekleyen: int | None = None
        self.susma_bitis = 0
        self.son_tepe: int | None = None

    def besle(self, blok: np.ndarray) -> np.ndarray | None:
        """Yeni örnekleri ekler; tamamlanmış bir vuruş varsa parçasını döndürür."""
        bas = self.tampon.toplam
        self.tampon.ekle(blok)
        son = self.tampon.toplam
        if son < self.hz * TABAN_S:
            return None
        if son - self.son_taban >= self.hz * 0.1:
            ref = self.tampon.aralik(son - int(self.hz * TABAN_S), son)[:, :3]
            self.taban = np.median(ref, axis=0)
            gurultu = float(np.median(np.linalg.norm(ref - self.taban, axis=1)))
            self.esik = max(EN_DUSUK_TEPE_G, GURULTU_KATI * gurultu)
            self.son_taban = son
        if self.bekleyen is None:
            # Tek örneklik gürültü darbelerini ele. İkili, FIFO blok sınırına denk gelebilir.
            ilk = max(bas - 1, self.susma_bitis, 0)
            if ilk < son:
                sapma = np.linalg.norm(self.tampon.aralik(ilk, son)[:, :3] - self.taban, axis=1)
                yuksek = sapma > self.esik
                asan = np.flatnonzero(yuksek[:-1] & yuksek[1:])
                if asan.size:
                    self.bekleyen = ilk + int(asan[0])
        if self.bekleyen is not None and son >= self.bekleyen + SONRA_ORNEK:
            baslangic = max(0, self.bekleyen - int(self.hz * ONCE_S))
            parca = self.tampon.aralik(baslangic, self.bekleyen + SONRA_ORNEK)
            tetik = self.bekleyen
            self.bekleyen = None
            # Geçmiş pencere susma süresinden uzun. Bir yankı eski tepeyi tekrar seçebilir.
            ivme = parca[:, :3] - np.median(parca[:, :3], axis=0)
            tepe = baslangic + int(np.argmax(np.linalg.norm(ivme, axis=1)))
            if self.son_tepe is not None and tepe <= self.son_tepe:
                return None
            self.son_tepe = tepe
            self.susma_bitis = tetik + int(self.hz * SUSMA_S)
            return parca
        return None


class Durum:
    """Panelin gösterdiği ortak durum (iş parçacıkları arasında kilitli)."""

    def __init__(self, siniflar: list[str], saglayicilar: list[str], esik: float) -> None:
        self.kilit = threading.Lock()
        self.siniflar = siniflar
        self.saglayicilar = saglayicilar
        self.guven_esigi = esik
        self.anahtar = {s: False for s in siniflar}
        self.olaylar: collections.deque = collections.deque(maxlen=12)
        self.sayac = {"vurus": 0, "belirsiz": 0, "bos": 0}
        self.no = 0
        self.tasma = 0
        self.basla = time.time()
        self.kaynak = "sensor"

    def olay(self, kayit: dict) -> None:
        with self.kilit:
            self.no += 1
            kayit["no"] = self.no
            if kayit["tur"] == "vurus":
                self.sayac["vurus"] += 1
                self.anahtar[kayit["bolge"]] = not self.anahtar[kayit["bolge"]]
                kayit["acik"] = self.anahtar[kayit["bolge"]]
            else:
                self.sayac[kayit["tur"]] += 1
            self.olaylar.appendleft(kayit)

    def sifirla(self) -> None:
        with self.kilit:
            self.sayac = {k: 0 for k in self.sayac}
            self.olaylar.clear()
            self.basla = time.time()

    def json(self) -> dict:
        with self.kilit:
            return {"siniflar": self.siniflar, "komutlar": {s: KOMUTLAR.get(s, s) for s in self.siniflar},
                    "saglayicilar": self.saglayicilar, "guven_esigi": self.guven_esigi,
                    "anahtar": dict(self.anahtar), "olaylar": list(self.olaylar), "sayac": dict(self.sayac),
                    "no": self.no, "tasma": self.tasma, "kaynak": self.kaynak, "sure_s": round(time.time() - self.basla)}


class Karar:
    """Parça → bölge kararı; süreleri ölçer, durumu ve günlüğü günceller."""

    def __init__(self, motor, meta: dict, durum: Durum, gunluk: Path | None) -> None:
        self.motor, self.meta, self.durum = motor, meta, durum
        self.gunluk = gunluk.open("a", encoding="utf-8") if gunluk else None

    def __call__(self, parca: np.ndarray, t_algi: float, gercek: str | None = None) -> dict:
        t0 = time.perf_counter()
        try:
            _, _, siddet = vurus_penceresi(parca)
            x = model_girdisi(parca, self.meta)
        except VurusYok as hata:
            kayit = {"tur": "bos", "neden": str(hata)}
        else:
            t1 = time.perf_counter()
            olas, _ = self.motor.calistir(x)
            t2 = time.perf_counter()
            i = int(np.argmax(olas))
            bolge = self.meta["siniflar"][i]
            kayit = {"tur": "vurus" if olas[i] >= self.durum.guven_esigi else "belirsiz", "bolge": bolge,
                     "guven": round(float(olas[i]), 3), "siddet_g": round(siddet, 4),
                     "olasiliklar": {s: round(float(p), 3) for s, p in zip(self.meta["siniflar"], olas)},
                     "model_ms": round((t2 - t1) * 1000, 2), "karar_ms": round((t2 - t0) * 1000, 2),
                     "algidan_ms": round((t2 - t_algi) * 1000, 1)}
        kayit["zaman"] = time.strftime("%H:%M:%S")
        if gercek is not None:
            kayit["gercek"] = gercek
        self.durum.olay(kayit)
        if self.gunluk:
            self.gunluk.write(json.dumps(kayit, ensure_ascii=False) + "\n")
            self.gunluk.flush()
        yazdir(kayit)
        return kayit


def yazdir(k: dict) -> None:
    if k["tur"] == "bos":
        print(f"{k['zaman']}  titreşim var ama vuruş penceresi yok ({k['neden']})", flush=True)
        return
    etiket = KOMUTLAR.get(k["bolge"], k["bolge"])
    if k["tur"] == "vurus":
        durum = "AÇIK" if k.get("acik") else "KAPALI"
        print(f"{k['zaman']}  #{k['no']:<3} {k['bolge']:<8} → {etiket} {durum:<6} güven %{k['guven'] * 100:.0f}  "
              f"şiddet {k['siddet_g'] * 1000:.0f} mg  model {k['model_ms']} ms  karar {k['karar_ms']} ms", flush=True)
    else:
        print(f"{k['zaman']}  #{k['no']:<3} belirsiz: {k['bolge']}? güven %{k['guven'] * 100:.0f}, eşiğin altında; "
              f"tuş sayılmadı", flush=True)


class Panel(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def yanit(self, govde: bytes, tur: str, kod: int = 200) -> None:
        self.send_response(kod)
        self.send_header("Content-Type", f"{tur}; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(govde)))
        self.end_headers()
        self.wfile.write(govde)

    def do_GET(self):
        if self.path == "/":
            return self.yanit((BURASI / "canli.html").read_bytes(), "text/html")
        if self.path == "/durum":
            return self.yanit(json.dumps(self.server.durum.json(), ensure_ascii=False).encode(), "application/json")
        self.send_error(404)

    def do_POST(self):
        if self.path == "/sifirla" and self.headers.get("X-Iz") == "1":
            self.server.durum.sifirla()
            return self.yanit(b"{}", "application/json")
        self.send_error(403)


def kayitlari_oynat(dizin: Path, hz: float, hizli: bool, sessiz_s: float = 0.6):
    """Test setindeki kayıtları araya sessizlik koyarak art arda verir (bilgisayarda deneme). (blok, gerçek) üretir."""
    with (dizin / "etiketler.csv").open(encoding="utf-8") as f:
        etiketler = [(r["dosya_adi"], r["deger"]) for r in csv.DictReader(f)]
    rng = np.random.default_rng(0)
    for ad, gercek in etiketler:
        ham = csv_oku(dizin / "ornekler" / ad).astype(np.float64)
        sessiz = np.median(ham, axis=0) + rng.normal(0, 0.002, (int(hz * sessiz_s), 6))
        for parca in (sessiz, ham):
            for i in range(0, len(parca), 32):
                yield parca[i:i + 32], gercek
                if not hizli:
                    time.sleep(32 / hz)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dizini", type=Path, default=TAKIM / "model")
    p.add_argument("--calistirici", choices=("tidl", "cpu"), default="tidl")
    p.add_argument("--guven", type=float, default=0.7, help="bu olasılığın altındaki kararlar tuş sayılmaz")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--aygit", default="/dev/spidev0.3")
    p.add_argument("--gunluk", type=Path, help="her olayı JSON satırı olarak bu dosyaya ekler")
    p.add_argument("--sure", type=float, help="bu kadar saniye sonra kapan (ölçüm için)")
    p.add_argument("--tekrar", type=Path, help="sensör yerine bu test seti klasörünü oynat")
    p.add_argument("--hizli", action="store_true", help="--tekrar ile beklemeden oynat")
    a = p.parse_args(argv)

    meta = json.loads((a.model_dizini / "model_meta.json").read_text(encoding="utf-8"))
    meta_dogrula(meta)
    from cikarim import CikarimMotoru
    motor = CikarimMotoru(a.model_dizini / "model.onnx", calistirici=a.calistirici)
    durum = Durum(meta["siniflar"], motor.aktif_saglayicilar, a.guven)
    karar = Karar(motor, meta, durum, a.gunluk)
    print(f"Model: {a.model_dizini / 'model.onnx'} | sağlayıcılar: {motor.aktif_saglayicilar} | güven eşiği %{a.guven * 100:.0f}",
          flush=True)

    sunucu = ThreadingHTTPServer(("127.0.0.1", a.port), Panel)
    sunucu.durum = durum
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    print(f"Panel: http://127.0.0.1:{a.port}  (Ctrl+C ile çık)", flush=True)

    bitis = time.monotonic() + a.sure if a.sure else None
    imu = None
    try:
        if a.tekrar:
            durum.kaynak = "kayit"
            hz = 1136.0
            algi = Algilayici(hz)
            dogru = toplam = 0
            for blok, gercek in kayitlari_oynat(a.tekrar, hz, a.hizli):
                parca = algi.besle(blok)
                if parca is not None:
                    k = karar(parca, time.perf_counter(), gercek)
                    if k["tur"] != "bos":
                        toplam += 1
                        dogru += k["tur"] == "vurus" and k["bolge"] == gercek
            print(f"Oynatma bitti: {toplam} vuruş algılandı, {dogru} tanesi doğru tuş (güven eşiği üstünde).", flush=True)
            return 0
        from imu import imu_ac
        imu = imu_ac(aygit=a.aygit, bolucu=0)
        hz = imu.nominal_hiz_hz
        algi = Algilayici(hz)
        print(f"Sensör açık: ICM-20948, {hz:.0f} Hz nominal. Masaya vurun.", flush=True)
        imu.fifo_sifirla()
        while bitis is None or time.monotonic() < bitis:
            ornekler, tasma = imu.fifo_oku()
            if tasma:
                durum.tasma += 1
                continue
            if not ornekler:
                time.sleep(0.003)
                continue
            parca = algi.besle(np.asarray(ornekler, dtype=np.float64))
            if parca is not None:
                karar(parca, time.perf_counter())
    except KeyboardInterrupt:
        pass
    finally:
        d = durum.json()
        print(f"\nÖzet: {d['sure_s']} sn, {d['sayac']['vurus']} tuş, {d['sayac']['belirsiz']} belirsiz, "
              f"{d['sayac']['bos']} pencere dışı titreşim, FIFO taşması {d['tasma']}.", flush=True)
        if imu is not None:
            imu.kapat()
        motor.kapat()
        sunucu.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
