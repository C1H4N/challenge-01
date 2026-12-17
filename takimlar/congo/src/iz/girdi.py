"""Ham kayıt → modelin beklediği girdi tensörü; model_meta.json doğrulaması."""

from __future__ import annotations

import numpy as np

from .ozellik import OZELLIK_SAYISI, ozellik
from .vurus import vurus_penceresi

GIRDI_TURU = "ozellik54"


def meta_dogrula(meta: dict) -> None:
    """model_meta.json'un İZ modeli için gerekli alanlarını denetler; eksikse açık hata verir."""
    eksik = [alan for alan in ("siniflar", "girdi", "ozellik_ort", "ozellik_std") if not meta.get(alan)]
    if eksik:
        raise ValueError(f"model_meta.json içinde eksik alan(lar): {', '.join(eksik)}")
    if meta["girdi"] != GIRDI_TURU:
        raise ValueError(f"model_meta.json 'girdi' = {meta['girdi']!r}; bu sürüm yalnızca {GIRDI_TURU!r} destekler")
    if len(meta["siniflar"]) < 2:
        raise ValueError("model_meta.json en az iki sınıf içermeli")
    for alan in ("ozellik_ort", "ozellik_std"):
        if len(meta[alan]) != OZELLIK_SAYISI:
            raise ValueError(f"model_meta.json '{alan}' {OZELLIK_SAYISI} değer içermeli, {len(meta[alan])} var")
    if min(meta["ozellik_std"]) <= 0:
        raise ValueError("model_meta.json 'ozellik_std' sıfır ya da negatif değer içeriyor")


def model_girdisi(ham, meta: dict) -> np.ndarray:
    """Ham kayıt (N, 6) → ölçeklenmiş (1, 54, 1, 1) float32 girdi. Vuruş yoksa iz.VurusYok yükselir."""
    pencere, _, _ = vurus_penceresi(ham)
    x = (ozellik(pencere) - np.asarray(meta["ozellik_ort"], dtype=np.float32)) / np.asarray(
        meta["ozellik_std"], dtype=np.float32)
    return x.reshape(1, OZELLIK_SAYISI, 1, 1).astype(np.float32)
