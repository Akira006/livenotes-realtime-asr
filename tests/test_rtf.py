"""Unit test perhitungan RTF dan jadwal buffer streaming (tanpa model, tanpa GPU)."""

import math

import pytest

from app.metrics.rtf import CallTiming, percentile, rtf_call, rtf_stream, summarize_calls
from bench.schedule import streaming_windows


# ---------------------------- RTF ----------------------------
def test_rtf_call_basic():
    assert rtf_call(CallTiming(0, buffer_sec=10.0, new_audio_sec=1.0, infer_sec=2.0)) == pytest.approx(0.2)


def test_rtf_stream_counts_reprocessing():
    # 5 detik audio baru, tapi setiap step memproses buffer yang makin panjang.
    # RTF_call kecil (0.1) namun RTF_stream harus menjumlahkan semua inference.
    timings = [CallTiming(0, b, 1.0, 0.1 * b) for b in (1, 2, 3, 4, 5)]
    assert rtf_stream(timings, audio_wall_sec=5.0) == pytest.approx((0.1 + 0.2 + 0.3 + 0.4 + 0.5) / 5)


def test_rtf_stream_two_streams_sum_inference_not_audio():
    # Dua stream paralel di waktu nyata, masing-masing 10 s: durasi audio TIDAK dijumlahkan.
    timings = [CallTiming(0, 5.0, 10.0, 3.0), CallTiming(1, 5.0, 10.0, 4.0)]
    assert rtf_stream(timings, audio_wall_sec=10.0) == pytest.approx(0.7)


def test_rtf_invalid_inputs():
    with pytest.raises(ValueError):
        rtf_call(CallTiming(0, 0.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        rtf_stream([], audio_wall_sec=0.0)


@pytest.mark.parametrize(
    "values,q,expected",
    [([1, 2, 3, 4], 50, 2.5), ([10], 95, 10), ([1, 2, 3, 4, 5], 0, 1), ([1, 2, 3, 4, 5], 100, 5),
     ([5, 1, 4, 2, 3], 25, 2.0)],
)
def test_percentile_matches_numpy_linear(values, q, expected):
    assert percentile(values, q) == pytest.approx(expected)


def test_summarize_calls_keys_and_values():
    timings = [CallTiming(0, 2.0, 1.0, 0.5), CallTiming(0, 4.0, 1.0, 1.0)]
    s = summarize_calls(timings, audio_wall_sec=2.0)
    assert s["n_calls"] == 2
    assert s["rtf_call_mean"] == pytest.approx(0.25)
    assert s["rtf_stream"] == pytest.approx(0.75)
    assert s["infer_ms_max"] == pytest.approx(1000)


# ---------------------------- Jadwal buffer ----------------------------
def test_windows_grow_until_trim():
    w = streaming_windows(total_sec=5, step_sec=1, trim_sec=15, keep_sec=5)
    assert [x.length_sec for x in w] == [1, 2, 3, 4, 5]
    assert all(x.start_sec == 0 for x in w)
    assert sum(x.new_audio_sec for x in w) == pytest.approx(5)


def test_windows_trim_keeps_tail():
    w = streaming_windows(total_sec=20, step_sec=1, trim_sec=15, keep_sec=5)
    # Detik ke-16 melewati trim -> buffer dipotong tersisa 5 s (11..16).
    assert w[15].end_sec == 16 and w[15].length_sec == pytest.approx(5)
    assert max(x.length_sec for x in w) <= 15 + 1e-9
    # Audio baru total tetap sama dengan durasi audio (tidak ada yang terlewat/terhitung ganda).
    assert sum(x.new_audio_sec for x in w) == pytest.approx(20)


def test_windows_last_partial_step():
    w = streaming_windows(total_sec=2.5, step_sec=1, trim_sec=15, keep_sec=5)
    assert [x.end_sec for x in w] == [1, 2, 2.5]
    assert w[-1].new_audio_sec == pytest.approx(0.5)


def test_windows_invalid():
    with pytest.raises(ValueError):
        streaming_windows(10, 0, 15, 5)
    with pytest.raises(ValueError):
        streaming_windows(10, 1, 5, 6)
    assert not math.isnan(streaming_windows(1, 1, 15, 5)[0].length_sec)
