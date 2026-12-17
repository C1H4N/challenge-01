"""İZ: tek kart üstü IMU ile vuruşun hangi bölgeye yapıldığını bulma.

Akış: ham IMU kaydı (N × 6: ax, ay, az [g], gx, gy, gz [°/sn])
  → vuruş tepesini bul, tepeye hizalı 144 örneklik pencereyi kes (vurus.py)
  → 54 özellik: ivme ve jiroskop için zaman bantlarındaki enerji payı ve kısa gecikmeli özilinti (ozellik.py)
  → eğitimdeki ortalama/sapma ile ölçekle, (1, 54, 1, 1) model girdisi (girdi.py)
  → ONNX modeli (TIDL ya da CPU) → bölge olasılıkları.

Bu tanım takım reposundaki deney kodunun (deney_proje.py, JIRO = True) birebir aynısıdır; 16 Aralık deneylerinin
kayıtları aynı özelliklerle yeniden kullanılabilir.
"""

from .girdi import GIRDI_TURU, meta_dogrula, model_girdisi
from .ozellik import OZELLIK_SAYISI, ozellik
from .vurus import ONCE, PENCERE_UZUNLUGU, SONRA, SUTUNLAR, VurusYok, csv_oku, vurus_penceresi

__all__ = [
    "GIRDI_TURU", "meta_dogrula", "model_girdisi",
    "OZELLIK_SAYISI", "ozellik",
    "ONCE", "PENCERE_UZUNLUGU", "SONRA", "SUTUNLAR", "VurusYok", "csv_oku", "vurus_penceresi",
]
