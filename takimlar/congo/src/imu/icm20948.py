"""ICM-20948 IMU sürücüsü (ivmeölçer + jiroskop), SPI üzerinden, saf Python.

Register adresleri ve bit alanları ICM-20948 veri sayfasındandır (TDK InvenSense DS-000189). SPI ayarları
(mode 3, okumada adresin 7. biti) T3 Gemstone'un resmi C örneğiyle aynıdır:
https://github.com/t3gemstone/examples/tree/main/imu (Apache-2.0).

Örnekleme FIFO üzerinden yapılır: sensör örnekleri kendi saatiyle FIFO'ya yazar, biz düzenli aralıklarla toplu
okuruz. Böylece Python'un zamanlama titremesi (jitter) örnekleme aralığını bozmaz.

Kartta doğrulanması gerekenler (src/imu_dogrula.py bunları ölçer): aygıt yolu, ölçülen örnekleme hızı,
FIFO çerçeve hizası (durağan kartta |ivme| ≈ 1 g olmalı).
"""

from __future__ import annotations

import struct
import time
from typing import Iterator, NamedTuple

# --------------------------------------------------------------------------- register haritası
REG_BANK_SEL = 0x7F  # her bankadan erişilir; banka = bit 5:4

# Banka 0
WHO_AM_I = 0x00
USER_CTRL = 0x03
PWR_MGMT_1 = 0x06
PWR_MGMT_2 = 0x07
INT_STATUS_2 = 0x1B  # FIFO_OVERFLOW_INT[4:0]; okununca temizlenir
ACCEL_XOUT_H = 0x2D  # 0x2D–0x32 ivme, 0x33–0x38 jiro
TEMP_OUT_H = 0x39
FIFO_EN_2 = 0x67
FIFO_RST = 0x68
FIFO_MODE = 0x69
FIFO_COUNTH = 0x70  # 13 bit sayaç: COUNTH[4:0] + COUNTL
FIFO_R_W = 0x72

# Banka 2
GYRO_SMPLRT_DIV = 0x00
GYRO_CONFIG_1 = 0x01
ODR_ALIGN_EN = 0x09
ACCEL_SMPLRT_DIV_1 = 0x10
ACCEL_SMPLRT_DIV_2 = 0x11
ACCEL_CONFIG = 0x14

# Bit değerleri
PWR_MGMT_1_SIFIRLA = 0x80
PWR_MGMT_1_UYAN_OTOSAAT = 0x01
PWR_MGMT_1_UYKU = 0x41
USER_CTRL_I2C_KAPALI = 0x10  # I2C_IF_DIS: yalnızca SPI
USER_CTRL_FIFO_ACIK = 0x40
FIFO_EN_2_IVME_JIRO = 0x1E  # ACCEL_FIFO_EN | GYRO_{X,Y,Z}_FIFO_EN

BEKLENEN_KIMLIK = 0xEA
CERCEVE = 12  # FIFO'da bir örnek: ivme XYZ + jiro XYZ, 16 bit big-endian (register sırası)
EN_COK_CERCEVE_OKUMA = 340  # tek SPI aktarımı 4096 baytı aşmasın

IVME_TEMEL_HZ = 1125.0  # ivme ODR = 1125 / (1 + bölücü)
JIRO_TEMEL_HZ = 1100.0  # jiro ODR = 1100 / (1 + bölücü)

IVME_ARALIKLARI = {2: (0, 16384.0), 4: (1, 8192.0), 8: (2, 4096.0), 16: (3, 2048.0)}  # g → (FS_SEL, LSB/g)
JIRO_ARALIKLARI = {250: (0, 131.0), 500: (1, 65.5), 1000: (2, 32.8), 2000: (3, 16.4)}  # dps → (FS_SEL, LSB/dps)

# DLPF yapılandırması (3 dB bant genişliği): ivme 0→246 Hz, 7→473 Hz; jiro 0→196,6 Hz, 7→361,4 Hz
DLPF_YUKSEK_HIZ = 7
DLPF_VARSAYILAN = 0


class IMUHatasi(RuntimeError):
    pass


class Ornek(NamedTuple):
    """Tek bir IMU örneği: ivme (g) ve açısal hız (derece/sn)."""

    ax: float
    ay: float
    az: float
    gx: float
    gy: float
    gz: float


class ICM20948:
    """`spi` nesnesi `aktar(bytes) -> bytes` ve `kapat()` sağlamalıdır (SpiAygiti ya da SahteICM20948)."""

    def __init__(self, spi, ivme_g: int = 8, jiro_dps: int = 1000, bolucu: int = 1, dlpf: int | None = None) -> None:
        if ivme_g not in IVME_ARALIKLARI:
            raise ValueError(f"ivme aralığı {sorted(IVME_ARALIKLARI)} g olmalı")
        if jiro_dps not in JIRO_ARALIKLARI:
            raise ValueError(f"jiro aralığı {sorted(JIRO_ARALIKLARI)} dps olmalı")
        if not 0 <= bolucu <= 255:
            raise ValueError("bölücü 0–255 olmalı")
        self.spi = spi
        self.ivme_g, self.jiro_dps, self.bolucu = ivme_g, jiro_dps, bolucu
        self.dlpf = (DLPF_YUKSEK_HIZ if bolucu == 0 else DLPF_VARSAYILAN) if dlpf is None else dlpf
        if not 0 <= self.dlpf <= 7:
            raise ValueError("DLPF 0–7 olmalı")
        self._ivme_lsb = IVME_ARALIKLARI[ivme_g][1]
        self._jiro_lsb = JIRO_ARALIKLARI[jiro_dps][1]
        self._banka_no: int | None = None
        self.tasma_sayisi = 0

    # ------------------------------------------------------------------ düşük seviye
    @property
    def nominal_hiz_hz(self) -> float:
        return IVME_TEMEL_HZ / (1 + self.bolucu)

    def _banka(self, banka: int) -> None:
        if banka != self._banka_no:
            self.spi.aktar(bytes([REG_BANK_SEL, banka << 4]))
            self._banka_no = banka

    def _oku(self, register: int, adet: int = 1) -> bytes:
        return self.spi.aktar(bytes([register | 0x80]) + bytes(adet))[1:]

    def _yaz(self, register: int, deger: int) -> None:
        self.spi.aktar(bytes([register & 0x7F, deger & 0xFF]))

    def _coz(self, ham: bytes) -> Ornek:
        ax, ay, az, gx, gy, gz = struct.unpack(">6h", ham)
        i, j = self._ivme_lsb, self._jiro_lsb
        return Ornek(ax / i, ay / i, az / i, gx / j, gy / j, gz / j)

    # ------------------------------------------------------------------ yapılandırma
    def baslat(self) -> None:
        self._banka_no = None
        self._banka(0)
        self._yaz(PWR_MGMT_1, PWR_MGMT_1_SIFIRLA)
        time.sleep(0.1)
        self._banka_no = None  # sıfırlama bankayı 0'a döndürür
        self._banka(0)
        self._yaz(PWR_MGMT_1, PWR_MGMT_1_UYAN_OTOSAAT)
        time.sleep(0.05)
        self._yaz(USER_CTRL, USER_CTRL_I2C_KAPALI)
        kimlik = self.kimlik()
        if kimlik != BEKLENEN_KIMLIK:
            raise IMUHatasi(f"WHO_AM_I 0x{kimlik:02X} okundu, 0x{BEKLENEN_KIMLIK:02X} bekleniyordu "
                            "(yanlış SPI aygıtı ya da bağlantı sorunu)")
        self._yaz(PWR_MGMT_2, 0x00)  # ivme ve jiroskobun tüm eksenleri açık

        ivme_fs = IVME_ARALIKLARI[self.ivme_g][0]
        jiro_fs = JIRO_ARALIKLARI[self.jiro_dps][0]
        self._banka(2)
        self._yaz(ODR_ALIGN_EN, 0x01)  # ivme ve jiro örnekleme başlangıçlarını hizala
        self._yaz(GYRO_SMPLRT_DIV, self.bolucu)
        self._yaz(GYRO_CONFIG_1, (self.dlpf << 3) | (jiro_fs << 1) | 0x01)  # FCHOICE=1: DLPF açık
        self._yaz(ACCEL_SMPLRT_DIV_1, (self.bolucu >> 8) & 0x0F)
        self._yaz(ACCEL_SMPLRT_DIV_2, self.bolucu & 0xFF)
        self._yaz(ACCEL_CONFIG, (self.dlpf << 3) | (ivme_fs << 1) | 0x01)
        self._banka(0)
        time.sleep(0.05)
        self.fifo_sifirla()

    def fifo_sifirla(self) -> None:
        self._banka(0)
        self._yaz(USER_CTRL, USER_CTRL_I2C_KAPALI)
        self._yaz(FIFO_EN_2, 0x00)
        self._yaz(FIFO_RST, 0x1F)
        self._yaz(FIFO_RST, 0x00)
        self._yaz(FIFO_MODE, 0x00)  # akış (stream) modu
        self._oku(INT_STATUS_2)  # bekleyen taşma bayrağını temizle
        self._yaz(FIFO_EN_2, FIFO_EN_2_IVME_JIRO)
        self._yaz(USER_CTRL, USER_CTRL_I2C_KAPALI | USER_CTRL_FIFO_ACIK)

    # ------------------------------------------------------------------ okuma
    def kimlik(self) -> int:
        self._banka(0)
        return self._oku(WHO_AM_I)[0]

    def sicaklik_c(self) -> float:
        self._banka(0)
        ham = struct.unpack(">h", self._oku(TEMP_OUT_H, 2))[0]
        return ham / 333.87 + 21.0

    def anlik_oku(self) -> Ornek:
        """FIFO'dan bağımsız, son ölçümü okur (yedek yöntem)."""
        self._banka(0)
        return self._coz(self._oku(ACCEL_XOUT_H, CERCEVE))

    def fifo_oku(self) -> tuple[list[Ornek], bool]:
        """FIFO'daki tam çerçeveleri okur. Taşma olduysa FIFO sıfırlanır ve (boş liste, True) döner."""
        self._banka(0)
        if self._oku(INT_STATUS_2)[0] & 0x1F:
            self.tasma_sayisi += 1
            self.fifo_sifirla()
            return [], True
        sayi = struct.unpack(">H", self._oku(FIFO_COUNTH, 2))[0] & 0x1FFF
        cerceve_sayisi = min(sayi // CERCEVE, EN_COK_CERCEVE_OKUMA)
        if cerceve_sayisi == 0:
            return [], False
        ham = self._oku(FIFO_R_W, cerceve_sayisi * CERCEVE)
        return [self._coz(ham[i:i + CERCEVE]) for i in range(0, len(ham), CERCEVE)], False

    def akis(self, bekleme_s: float = 0.005) -> Iterator[list[Ornek]]:
        """Sürekli okuma: her adımda yeni örnek listesini verir (boş olabilir). Taşmalar `tasma_sayisi`'nda sayılır."""
        while True:
            ornekler, _ = self.fifo_oku()
            yield ornekler
            time.sleep(bekleme_s)

    def kapat(self) -> None:
        try:
            self._banka(0)
            self._yaz(USER_CTRL, USER_CTRL_I2C_KAPALI)
            self._yaz(PWR_MGMT_1, PWR_MGMT_1_UYKU)
        finally:
            self.spi.kapat()

    def ayarlar(self) -> dict:
        return {"ivme_araligi_g": self.ivme_g, "jiro_araligi_dps": self.jiro_dps, "bolucu": self.bolucu,
                "dlpf": self.dlpf, "nominal_hiz_hz": round(self.nominal_hiz_hz, 3)}
