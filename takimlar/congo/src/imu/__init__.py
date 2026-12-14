"""Congo — O1 kartının ICM-20948 IMU'su için saf Python sürücü, sahte sensör ve yardımcılar."""

from .icm20948 import ICM20948, IMUHatasi, Ornek

__all__ = ["ICM20948", "IMUHatasi", "Ornek", "imu_ac"]


def imu_ac(sahte: bool = False, aygit: str = "/dev/spidev0.3", **ayarlar) -> ICM20948:
    """Gerçek (spidev) ya da sahte IMU'yu açar ve başlatır."""
    if sahte:
        from .sahte import SahteICM20948
        spi = SahteICM20948()
    else:
        from .spi import SpiAygiti
        spi = SpiAygiti(aygit)
    imu = ICM20948(spi, **ayarlar)
    try:
        imu.baslat()
    except Exception:
        spi.kapat()
        raise
    return imu
