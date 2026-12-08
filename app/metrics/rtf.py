"""Perhitungan Real-Time Factor (RTF), murni tanpa model supaya bisa di-unit-test.

Dua definisi dipakai dan SELALU dilaporkan terpisah (prompt §4.6):

- RTF_call   = waktu inference satu panggilan / panjang buffer yang diproses panggilan itu.
               Mengukur seberapa cepat model memproses audio. Inilah "RTF" yang biasa
               dilaporkan untuk transkripsi file.

- RTF_stream = total waktu inference (semua stream) / durasi audio BARU yang masuk.
               Ini yang menentukan sistem tertinggal atau tidak. LocalAgreement memproses
               ulang seluruh buffer setiap step, jadi satu detik audio baru bisa memicu
               inference atas 15 detik buffer. Akibatnya RTF_stream bisa jauh lebih besar
               dari RTF_call.

Syarat real-time: RTF_stream < 1. Kalau >= 1, antrian audio terus menumpuk dan latency
naik tanpa batas.

Untuk 2 stream yang berbicara BERSAMAAN dengan satu model (scheduler serial), waktu
inference kedua stream dijumlahkan, sedangkan durasi audio baru = durasi satu stream,
karena keduanya berjalan di waktu nyata yang sama.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean


@dataclass(frozen=True)
class CallTiming:
    """Satu panggilan inference dalam simulasi streaming."""

    stream_idx: int
    buffer_sec: float   # panjang buffer yang diproses panggilan ini
    new_audio_sec: float  # audio baru yang masuk sejak panggilan sebelumnya di stream ini
    infer_sec: float    # waktu wall-clock inference (termasuk decode seluruh segmen)


def rtf_call(timing: CallTiming) -> float:
    """RTF satu panggilan = waktu inference / panjang buffer."""
    if timing.buffer_sec <= 0:
        raise ValueError("buffer_sec harus > 0")
    return timing.infer_sec / timing.buffer_sec


def rtf_stream(timings: list[CallTiming], audio_wall_sec: float) -> float:
    """RTF streaming = total inference semua stream / durasi audio wall-clock.

    Args:
        timings: semua panggilan dari semua stream.
        audio_wall_sec: durasi audio per stream (stream berjalan paralel di waktu nyata,
            jadi durasinya tidak dijumlahkan antar stream).
    """
    if audio_wall_sec <= 0:
        raise ValueError("audio_wall_sec harus > 0")
    return sum(t.infer_sec for t in timings) / audio_wall_sec


def percentile(values: list[float], q: float) -> float:
    """Persentil dengan interpolasi linear (sama dengan numpy default), tanpa numpy.

    Args:
        values: data (tidak harus terurut).
        q: persentil 0–100.
    """
    if not values:
        raise ValueError("values kosong")
    if not 0 <= q <= 100:
        raise ValueError("q harus 0–100")
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def summarize_calls(timings: list[CallTiming], audio_wall_sec: float) -> dict[str, float]:
    """Ringkasan metrik dari satu run simulasi streaming.

    `infer_ms_p95` berguna sebagai pendekatan kasar komponen inference pada latency
    tentative: kata baru baru bisa tampil setelah satu panggilan inference selesai.
    """
    calls = [rtf_call(t) for t in timings]
    infer_ms = [t.infer_sec * 1000 for t in timings]
    return {
        "n_calls": float(len(timings)),
        "rtf_call_mean": mean(calls),
        "rtf_call_p95": percentile(calls, 95),
        "rtf_stream": rtf_stream(timings, audio_wall_sec),
        "infer_ms_p50": percentile(infer_ms, 50),
        "infer_ms_p95": percentile(infer_ms, 95),
        "infer_ms_max": max(infer_ms),
    }
