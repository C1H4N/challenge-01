"""Linux spidev üzerinden SPI aktarımı — saf Python (yalnızca standart kütüphane).

pip paketi ya da derleme gerektirmez; referans ortamda (Ubuntu 22.04, Python 3.10) doğrudan çalışır.
ioctl sabitleri ve `struct spi_ioc_transfer` düzeni Linux `include/uapi/linux/spi/spidev.h` dosyasındaki gibidir.
"""

from __future__ import annotations

import ctypes
import os
import struct

SPI_IOC_MAGIC = ord("k")


def _iow(numara: int, boyut: int) -> int:
    """Linux _IOW(type, nr, size) makrosu: yazma yönü (1) << 30."""
    return (1 << 30) | (boyut << 16) | (SPI_IOC_MAGIC << 8) | numara


# struct spi_ioc_transfer: tx_buf u64, rx_buf u64, len u32, speed_hz u32, delay_usecs u16,
# bits_per_word u8, cs_change u8, tx_nbits u8, rx_nbits u8, word_delay_usecs u8, pad u8 → 32 bayt
SPI_AKTARIM_BICIMI = "=QQIIHBBBBBB"
SPI_AKTARIM_BOYUTU = struct.calcsize(SPI_AKTARIM_BICIMI)

SPI_IOC_MESSAGE_1 = _iow(0, SPI_AKTARIM_BOYUTU)
SPI_IOC_WR_MODE = _iow(1, 1)
SPI_IOC_WR_BITS_PER_WORD = _iow(3, 1)
SPI_IOC_WR_MAX_SPEED_HZ = _iow(4, 4)

# spidev'in varsayılan tampon sınırı (bufsiz) 4096 bayttır; tek aktarım bunu aşmamalı.
EN_BUYUK_AKTARIM = 4096


class SpiAygiti:
    """Tek bir spidev aygıtı (ör. /dev/spidev0.3). `aktar` tam çift yönlü (full-duplex) aktarım yapar."""

    def __init__(self, yol: str = "/dev/spidev0.3", hiz_hz: int = 7_000_000, mod: int = 3) -> None:
        import fcntl  # yalnızca Linux'ta var; PC'de sahte aygıt kullanılır

        self._fcntl = fcntl
        self.yol = yol
        self.hiz_hz = hiz_hz
        try:
            self._fd = os.open(yol, os.O_RDWR)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"{yol} bulunamadı. Kartta `ls -l /dev/spidev*` ile SPI aygıtlarını listeleyin; "
                "IMU T3 dokümantasyonuna göre /dev/spidev0.3'te olmalı."
            ) from None
        except PermissionError:
            raise PermissionError(f"{yol} açılamadı: komutu sudo ile çalıştırın.") from None
        fcntl.ioctl(self._fd, SPI_IOC_WR_MODE, struct.pack("=B", mod))
        fcntl.ioctl(self._fd, SPI_IOC_WR_BITS_PER_WORD, struct.pack("=B", 8))
        fcntl.ioctl(self._fd, SPI_IOC_WR_MAX_SPEED_HZ, struct.pack("=I", hiz_hz))

    def aktar(self, veri: bytes) -> bytes:
        uzunluk = len(veri)
        if not 0 < uzunluk <= EN_BUYUK_AKTARIM:
            raise ValueError(f"SPI aktarımı 1–{EN_BUYUK_AKTARIM} bayt olmalı, {uzunluk} verildi")
        giden = ctypes.create_string_buffer(bytes(veri), uzunluk)
        gelen = ctypes.create_string_buffer(uzunluk)
        aktarim = struct.pack(SPI_AKTARIM_BICIMI, ctypes.addressof(giden), ctypes.addressof(gelen),
                              uzunluk, self.hiz_hz, 0, 8, 0, 0, 0, 0, 0)
        self._fcntl.ioctl(self._fd, SPI_IOC_MESSAGE_1, aktarim)
        return gelen.raw

    def kapat(self) -> None:
        if getattr(self, "_fd", None) is not None:
            os.close(self._fd)
            self._fd = None
