"""İZ modelini eğitir ve ONNX'e aktarır (bilgisayarda çalışır; PyTorch, scikit-learn ve onnx ister).

Örnek:
    python training/iz_egit.py --oturum veri/oturum1.jsonl veri/oturum2.jsonl --cikti model

1. Kayıtlardan 54 özellik çıkarılır (src/iz, karttaki çıkarımla aynı kod).
2. Doğrulama: birden fazla oturum varsa "bir oturumu dışarıda bırak", tek oturum varsa tabakalı 5 katlı çapraz doğrulama.
   Aynı katlarda iki taban çizgisi (ölçeklenmiş 3-NN ve lojistik regresyon) ve küçük sinir ağı karşılaştırılır.
   Test seti burada KULLANILMAZ; test seti ayrı oturumdan, eğitimde hiç görülmemiş vuruşlardan oluşur.
3. Son model bütün verilerle eğitilir ve ONNX'e aktarılır. Ağ 1×1 evrişimlerden oluşur (TIDL'in kesin desteklediği
   katmanlar): girdi (1, 54, 1, 1) → 32 → 16 → sınıf sayısı; tek çıkış "logitler" (1, sınıf, 1, 1).
4. model_meta.json: sınıf sırası, özellik ölçekleme değerleri ve eğitim bilgisi. kalibrasyon.npy: TIDL nicemlemesi için.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from iz_veri import veri_seti  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iz import GIRDI_TURU, ONCE, OZELLIK_SAYISI, SONRA  # noqa: E402


class IzAgi(torch.nn.Module):
    """Özellik vektörü üzerinde küçük çok katmanlı ağ; TIDL uyumu için 1×1 evrişimlerle yazıldı."""

    def __init__(self, sinif_sayisi: int, gizli: tuple[int, int] = (32, 16), birakma: float = 0.2) -> None:
        super().__init__()
        self.govde = torch.nn.Sequential(
            torch.nn.Conv2d(OZELLIK_SAYISI, gizli[0], 1), torch.nn.ReLU(), torch.nn.Dropout(birakma),
            torch.nn.Conv2d(gizli[0], gizli[1], 1), torch.nn.ReLU(),
        )
        self.bas = torch.nn.Conv2d(gizli[1], sinif_sayisi, 1)

    def forward(self, x: torch.Tensor):
        gomme = self.govde(x)
        return torch.flatten(self.bas(gomme), 1), torch.flatten(gomme, 1)


def tohumla(tohum: int) -> None:
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)


def ag_egit(X: np.ndarray, y: np.ndarray, sinif_sayisi: int, tohum: int, epok: int = 400) -> IzAgi:
    tohumla(tohum)
    model = IzAgi(sinif_sayisi)
    eniyilestirici = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-3)
    kayip_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    xt = torch.from_numpy(X.reshape(-1, OZELLIK_SAYISI, 1, 1).astype(np.float32))
    yt = torch.from_numpy(y.astype(np.int64))
    model.train()
    for _ in range(epok):
        eniyilestirici.zero_grad()
        kayip = kayip_fn(model(xt)[0], yt)
        kayip.backward()
        eniyilestirici.step()
    model.eval()
    return model


def ag_tahmin(model: IzAgi, X: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model(torch.from_numpy(X.reshape(-1, OZELLIK_SAYISI, 1, 1).astype(np.float32)))[0].argmax(1).numpy()


def katlar(y: np.ndarray, oturum: np.ndarray, tohum: int):
    if len(set(oturum)) >= 2:
        return "bir oturumu dışarıda bırak", list(LeaveOneGroupOut().split(np.zeros(len(y)), y, oturum))
    k = int(min(5, np.bincount(np.unique(y, return_inverse=True)[1]).min()))
    return f"tabakalı {k} katlı çapraz doğrulama", list(StratifiedKFold(k, shuffle=True, random_state=tohum).split(
        np.zeros(len(y)), y))


def dogrula(X: np.ndarray, y_id: np.ndarray, kat_listesi, sinif_sayisi: int, tohum: int) -> dict:
    tahminler = {"3-NN": np.zeros_like(y_id), "lojistik": np.zeros_like(y_id), "iz_agi": np.zeros_like(y_id)}
    for egitim_i, dogrulama_i in kat_listesi:
        olcek = StandardScaler().fit(X[egitim_i])
        Xe, Xd = olcek.transform(X[egitim_i]), olcek.transform(X[dogrulama_i])
        tahminler["3-NN"][dogrulama_i] = KNeighborsClassifier(3).fit(Xe, y_id[egitim_i]).predict(Xd)
        tahminler["lojistik"][dogrulama_i] = LogisticRegression(C=0.5, max_iter=5000).fit(
            Xe, y_id[egitim_i]).predict(Xd)
        tahminler["iz_agi"][dogrulama_i] = ag_tahmin(ag_egit(Xe, y_id[egitim_i], sinif_sayisi, tohum), Xd)
    return {ad: {"dogruluk": round(float((t == y_id).mean()), 4),
                 "makro_f1": round(float(f1_score(y_id, t, average="macro")), 4)} for ad, t in tahminler.items()}


class _OnnxSarmal(torch.nn.Module):
    """Dışa aktarma için: yalnızca Conv/ReLU, tek çıkış (1, sınıf, 1, 1). Flatten ve ara çıkış yok (TIDL için en sade)."""

    def __init__(self, model: IzAgi) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.bas(self.model.govde(x))


def onnx_aktar(model: IzAgi, yol: Path) -> None:
    ornek = torch.zeros(1, OZELLIK_SAYISI, 1, 1)
    torch.onnx.export(_OnnxSarmal(model).eval(), ornek, str(yol), input_names=["ozellik"], output_names=["logitler"],
                      opset_version=13, dynamo=False)
    # TIDL, ara katmanların boyutunu bilmezse hiçbir katmanı hızlandırıcıya almaz ("Unknown input dimension");
    # şekil çıkarımı bütün ara tensörlerin boyutunu modele yazar.
    import onnx
    model_onnx = onnx.shape_inference.infer_shapes(onnx.load(str(yol)), strict_mode=True)
    onnx.checker.check_model(model_onnx)
    onnx.save(model_onnx, str(yol))


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--oturum", type=Path, nargs="+", required=True, help="deney.py JSONL oturum dosyaları")
    a.add_argument("--asama", nargs="+", default=["eğitim", "test"], help="kullanılacak aşamalar")
    a.add_argument("--cikti", type=Path, default=Path("model"), help="model.onnx ve model_meta.json klasörü")
    a.add_argument("--kalibrasyon", type=Path, default=None, help="kalibrasyon.npy yolu (varsayılan: training/kalibrasyon.npy; TIDL derlemesi bunu kullanır)")
    a.add_argument("--tohum", type=int, default=0)
    a.add_argument("--epok", type=int, default=400)
    ayar = a.parse_args(argv)

    veri = veri_seti(ayar.oturum, tuple(ayar.asama))
    siniflar = sorted(set(veri.y.tolist()))
    y_id = np.array([siniflar.index(s) for s in veri.y])
    print(f"{len(veri.y)} vuruş, {len(set(veri.oturum))} oturum, sınıflar {siniflar}; atlanan {len(veri.atlanan)}")
    for s in siniflar:
        print(f"  {s}: {int((veri.y == s).sum())}")

    yontem, kat_listesi = katlar(veri.y, veri.oturum, ayar.tohum)
    sonuclar = dogrula(veri.X, y_id, kat_listesi, len(siniflar), ayar.tohum)
    print(f"Doğrulama ({yontem}):")
    for ad, r in sonuclar.items():
        print(f"  {ad:9} doğruluk {r['dogruluk']:.3f}  Makro-F1 {r['makro_f1']:.3f}")

    ort = veri.X.mean(axis=0)
    std = veri.X.std(axis=0)
    std[std < 1e-8] = 1.0
    Xs = (veri.X - ort) / std
    model = ag_egit(Xs, y_id, len(siniflar), ayar.tohum, ayar.epok)

    ayar.cikti.mkdir(parents=True, exist_ok=True)
    onnx_yolu = ayar.cikti / "model.onnx"
    onnx_aktar(model, onnx_yolu)

    import onnxruntime as ort_rt
    oturum = ort_rt.InferenceSession(str(onnx_yolu), providers=["CPUExecutionProvider"])
    ilk = Xs[:1].reshape(1, OZELLIK_SAYISI, 1, 1).astype(np.float32)
    onnx_logit = oturum.run(["logitler"], {"ozellik": ilk})[0].reshape(1, -1)
    with torch.no_grad():
        torch_logit = model(torch.from_numpy(ilk))[0].numpy()
    fark = float(np.abs(onnx_logit - torch_logit).max())
    if fark > 1e-4:
        raise RuntimeError(f"ONNX ile PyTorch çıktıları uyuşmuyor (fark {fark})")

    meta = {
        "siniflar": siniflar,
        "girdi": GIRDI_TURU,
        "ozellik_ort": [round(float(v), 8) for v in ort],
        "ozellik_std": [round(float(v), 8) for v in std],
        "pencere": {"once": ONCE, "sonra": SONRA},
        "egitim": {
            "tarih": datetime.now().isoformat(timespec="seconds"),
            "oturumlar": sorted(set(veri.oturum.tolist())),
            "asamalar": list(ayar.asama),
            "ornek_sayisi": int(len(veri.y)),
            "sinif_basina": {s: int((veri.y == s).sum()) for s in siniflar},
            "atlanan": len(veri.atlanan),
            "dogrulama_yontemi": yontem,
            "dogrulama": sonuclar,
            "tohum": ayar.tohum,
            "epok": ayar.epok,
            "mimari": "1x1 evrişimli MLP: 54 → 32 → 16 → sınıf",
        },
    }
    (ayar.cikti / "model_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")

    kal_yolu = ayar.kalibrasyon or (Path(__file__).resolve().parent / "kalibrasyon.npy")
    kal_yolu.parent.mkdir(parents=True, exist_ok=True)
    np.save(kal_yolu, Xs.reshape(-1, OZELLIK_SAYISI, 1, 1).astype(np.float32))
    print(f"Yazıldı: {onnx_yolu}, {ayar.cikti / 'model_meta.json'}, {kal_yolu} (ONNX ↔ PyTorch fark {fark:.1e})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
