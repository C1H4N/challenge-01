"""TIDL hızlandırıcısı (TI C7x + MMA) dostu 2B spektrogram CNN mimarisi.

Kullanılan tüm operatörler TIDL 11.0 tarafından doğrudan hızlandırılır:
Conv2d, BatchNorm2d, ReLU, MaxPool2d, AvgPool2d (sabit çekirdek), Flatten, Linear.
Dinamik şekil üreten AdaptiveAvgPool2d, 1D-Conv, LayerNorm ya da egzotik aktivasyonlar
kullanılmaz.

Giriş:  (1, 6, 64, 32)  — 6 IMU kanalı × 64 frekans bölmesi × 32 zaman çerçevesi
Çıkışlar:
  - logitler: (1, sinif_sayisi) — bilinen sınıf puanları
  - gomme:    (1, 128)          — Mahalanobis bilinmeyen anomali skoru için öznitelik vektörü
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class ConvBlok(nn.Module):
    def __init__(self, giris_kanal: int, cikis_kanal: int, havuzla: bool = True) -> None:
        super().__init__()
        katmanlar: list[nn.Module] = [
            nn.Conv2d(giris_kanal, cikis_kanal, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(cikis_kanal),
            nn.ReLU(inplace=True),
        ]
        if havuzla:
            katmanlar.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.blok = nn.Sequential(*katmanlar)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blok(x)


class SpektrogramCNN(nn.Module):
    """Sabit (1, 6, 64, 32) girişli, çift çıkışlı (logitler + gömme) 2B CNN."""

    def __init__(self, sinif_sayisi: int, giris_kanali: int = 6, gomme_boyutu: int = 128) -> None:
        super().__init__()
        self.sinif_sayisi = sinif_sayisi
        self.gomme_boyutu = gomme_boyutu

        # (6, 64, 32) → (32, 32, 16) → (64, 16, 8) → (128, 8, 4) → (128, 8, 4) → (128, 1, 1)
        self.ozellikler = nn.Sequential(
            ConvBlok(giris_kanali, 32, havuzla=True),
            ConvBlok(32, 64, havuzla=True),
            ConvBlok(64, 128, havuzla=True),
            ConvBlok(128, gomme_boyutu, havuzla=False),
            nn.AvgPool2d(kernel_size=(8, 4), stride=(8, 4)),
        )
        self.duzlestir = nn.Flatten(start_dim=1)
        self.siniflandirici = nn.Linear(gomme_boyutu, sinif_sayisi)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gomme = self.duzlestir(self.ozellikler(x))
        logitler = self.siniflandirici(gomme)
        return logitler, gomme


def onnx_aktar(model: SpektrogramCNN, cikti_yolu: Path, opset: int = 13) -> Path:
    """Eğitilmiş modeli sabit (1, 6, 64, 32) girişiyle ONNX'e aktarır."""
    model.eval()
    ornek_girdi = torch.zeros((1, 6, 64, 32), dtype=torch.float32)
    cikti_yolu.parent.mkdir(parents=True, exist_ok=True)
    # PyTorch 2.x ortamlarında legacy TorchScript dışa aktarıcısı ONNX/TIDL uyumluluğu için en kararlı yoldur.
    ek_secenekler = {}
    try:
        import inspect
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            ek_secenekler["dynamo"] = False
    except (TypeError, ValueError):
        pass

    torch.onnx.export(
        model.cpu(),
        ornek_girdi,
        str(cikti_yolu),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["spektrogram"],
        output_names=["logitler", "gomme"],
        **ek_secenekler,
    )
    return cikti_yolu
