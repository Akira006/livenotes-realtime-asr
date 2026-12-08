"""Jadwal buffer untuk simulasi pola streaming (murni, bisa di-unit-test).

Kenapa disimulasikan dan bukan cuma transcribe file utuh: aplikasi tidak pernah
men-transcribe file utuh. Setiap `min_chunk_sec`, OnlineProcessor menjalankan Whisper
pada SELURUH buffer saat ini (bisa sampai `buffer_trim_sec`). Benchmark yang hanya
memakai file utuh akan terlalu optimistis.

Pendekatan pemotongan: saat buffer melebihi `buffer_trim_sec`, awal buffer dibuang
sehingga panjangnya tersisa `trim_keep_sec`. LocalAgreement sebenarnya memotong di
batas kalimat yang sudah committed (posisinya bervariasi); angka tetap dipakai di sini
supaya benchmark deterministik dan bisa diulang.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Window:
    """Potongan audio yang diproses dalam satu panggilan inference (dalam detik)."""

    start_sec: float
    end_sec: float
    new_audio_sec: float

    @property
    def length_sec(self) -> float:
        return self.end_sec - self.start_sec


def streaming_windows(
    total_sec: float,
    step_sec: float,
    trim_sec: float,
    keep_sec: float,
) -> list[Window]:
    """Hasilkan urutan window yang akan di-inference selama audio diputar.

    Args:
        total_sec: durasi audio.
        step_sec: audio baru per step (= min_chunk_sec).
        trim_sec: buffer dipotong jika melebihi nilai ini.
        keep_sec: panjang buffer yang disisakan setelah dipotong.

    Returns:
        Daftar Window terurut waktu. Step terakhir boleh lebih pendek dari step_sec.
    """
    if step_sec <= 0 or total_sec <= 0:
        raise ValueError("step_sec dan total_sec harus > 0")
    if not 0 < keep_sec <= trim_sec:
        raise ValueError("harus 0 < keep_sec <= trim_sec")

    windows: list[Window] = []
    buf_start = 0.0
    end = 0.0
    eps = 1e-9
    while end < total_sec - eps:
        new_end = min(end + step_sec, total_sec)
        new_audio = new_end - end
        end = new_end
        if end - buf_start > trim_sec + eps:
            buf_start = end - keep_sec
        windows.append(Window(round(buf_start, 6), round(end, 6), round(new_audio, 6)))
    return windows
