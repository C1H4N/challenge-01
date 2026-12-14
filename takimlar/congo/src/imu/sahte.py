"""SPI seviyesinde sahte ICM-20948: kart olmadan (PC'de) sürücüyü, kaydediciyi ve testleri çalıştırmak için.

Gerçek sensörün register davranışını taklit eder: banka seçimi, WHO_AM_I, sıfırlama, örnekleme bölücüsü,
ölçek aralıkları, FIFO (akış modu, taşma bayrağı). Sinyal: z ekseninde 1 g yerçekimi + seçilen frekansta
titreşim + gürültü. Gerçek veriyle karıştırılmasın diye kayıtların meta verisine `sahte: true` yazılır.
"""

from __future__ import annotations

import math
import random
import struct
import time
from typing import Callable

from .icm20948 import (ACCEL_CONFIG, ACCEL_SMPLRT_DIV_1, ACCEL_SMPLRT_DIV_2, ACCEL_XOUT_H, BEKLENEN_KIMLIK, CERCEVE,
                       FIFO_COUNTH, FIFO_EN_2, FIFO_EN_2_IVME_JIRO, FIFO_R_W, FIFO_RST, GYRO_CONFIG_1, INT_STATUS_2,
                       IVME_ARALIKLARI, IVME_TEMEL_HZ, JIRO_ARALIKLARI, PWR_MGMT_1, REG_BANK_SEL, TEMP_OUT_H,
                       USER_CTRL, USER_CTRL_FIFO_ACIK, WHO_AM_I)

_IVME_LSB = {fs: lsb for fs, lsb in IVME_ARALIKLARI.values()}
_JIRO_LSB = {fs: lsb for fs, lsb in JIRO_ARALIKLARI.values()}


class SahteICM20948:
    """`aktar(bytes) -> bytes` arayüzüyle SpiAygiti'nin yerine geçer."""

    def __init__(self, titresim_hz: float = 20.0, genlik_g: float = 0.05, gurultu_g: float = 0.004,
                 saat: Callable[[], float] = time.monotonic, tohum: int = 0, fifo_boyutu: int = 512) -> None:
        self.titresim_hz, self.genlik_g, self.gurultu_g = titresim_hz, genlik_g, gurultu_g
        self.saat = saat
        self.fifo_boyutu = fifo_boyutu
        self._rastgele = random.Random(tohum)
        self._sifirla()

    def _sifirla(self) -> None:
        self.banka = 0
        self.reg: dict[tuple[int, int], int] = {}
        self.fifo = bytearray()
        self.tasma = False
        self._son_t: float | None = None
        self._birikim = 0.0
        self._ornek_no = 0

    # ------------------------------------------------------------------ sinyal üretimi
    def _fifo_acik(self) -> bool:
        return bool(self.reg.get((0, USER_CTRL), 0) & USER_CTRL_FIFO_ACIK) and \
            self.reg.get((0, FIFO_EN_2), 0) == FIFO_EN_2_IVME_JIRO

    def hiz_hz(self) -> float:
        bolucu = ((self.reg.get((2, ACCEL_SMPLRT_DIV_1), 0) & 0x0F) << 8) | self.reg.get((2, ACCEL_SMPLRT_DIV_2), 0)
        return IVME_TEMEL_HZ / (1 + bolucu)

    def _cerceve(self) -> bytes:
        t = self._ornek_no / self.hiz_hz()
        self._ornek_no += 1
        ivme_lsb = _IVME_LSB[(self.reg.get((2, ACCEL_CONFIG), 0) >> 1) & 0x03]
        jiro_lsb = _JIRO_LSB[(self.reg.get((2, GYRO_CONFIG_1), 0) >> 1) & 0x03]
        faz = 2 * math.pi * self.titresim_hz * t
        g = self._rastgele.gauss
        ivme = (self.genlik_g * math.sin(faz) + g(0, self.gurultu_g),
                0.5 * self.genlik_g * math.sin(2 * faz) + g(0, self.gurultu_g),
                1.0 + g(0, self.gurultu_g))
        jiro = (2.0 * math.sin(faz) + g(0, 0.1), g(0, 0.1), 1.0 * math.cos(faz) + g(0, 0.1))
        degerler = [round(v * ivme_lsb) for v in ivme] + [round(v * jiro_lsb) for v in jiro]
        return struct.pack(">6h", *(max(-32768, min(32767, d)) for d in degerler))

    def _uret(self) -> None:
        simdi = self.saat()
        if not self._fifo_acik() or self._son_t is None:
            self._son_t = simdi
            return
        self._birikim += (simdi - self._son_t) * self.hiz_hz()
        self._son_t = simdi
        adet, self._birikim = int(self._birikim), self._birikim - int(self._birikim)
        for _ in range(adet):
            if len(self.fifo) + CERCEVE > self.fifo_boyutu:  # akış modu: en eski veri ezilir
                del self.fifo[:CERCEVE]
                self.tasma = True
            self.fifo += self._cerceve()

    # ------------------------------------------------------------------ SPI arayüzü
    def aktar(self, veri: bytes) -> bytes:
        adres, okuma, adet = veri[0] & 0x7F, bool(veri[0] & 0x80), len(veri) - 1
        self._uret()
        if not okuma:
            deger = veri[1]
            if adres == REG_BANK_SEL:
                self.banka = (deger >> 4) & 0x03
            elif self.banka == 0 and adres == PWR_MGMT_1 and deger & 0x80:
                self._sifirla()
            else:
                if self.banka == 0 and adres == FIFO_RST and deger & 0x1F:
                    self.fifo.clear()
                    self._birikim = 0.0
                self.reg[(self.banka, adres)] = deger
            return bytes(len(veri))

        if self.banka == 0 and adres == WHO_AM_I:
            yanit = bytes([BEKLENEN_KIMLIK])
        elif self.banka == 0 and adres == INT_STATUS_2:
            yanit = bytes([0x1F if self.tasma else 0x00])
            self.tasma = False
        elif self.banka == 0 and adres == FIFO_COUNTH:
            yanit = struct.pack(">H", len(self.fifo))
        elif self.banka == 0 and adres == FIFO_R_W:
            yanit = bytes(self.fifo[:adet])
            del self.fifo[:adet]
        elif self.banka == 0 and adres == ACCEL_XOUT_H:
            yanit = self._cerceve()
        elif self.banka == 0 and adres == TEMP_OUT_H:
            yanit = struct.pack(">h", round((35.0 - 21.0) * 333.87))
        else:
            yanit = bytes(self.reg.get((self.banka, adres + i), 0) for i in range(adet))
        return b"\x00" + yanit[:adet].ljust(adet, b"\x00")

    def kapat(self) -> None:
        pass
