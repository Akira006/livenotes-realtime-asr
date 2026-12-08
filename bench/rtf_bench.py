"""Benchmark RTF faster-whisper untuk keputusan ukuran model (P0).

Menjawab satu pertanyaan desain (§15 langkah 1): model mana yang masih real-time
(RTF_stream < 1) di target machine dengan DUA stream aktif?

Mode yang diuji untuk setiap kombinasi model/device/compute_type di config.yaml:
  - file            : transcribe audio utuh sekali (RTF "klasik", sebagai pembanding).
  - stream x1       : simulasi pola streaming satu stream (lihat bench/schedule.py).
  - stream x2 serial: dua stream, satu model, satu worker bergantian. Ini desain §4.3.
  - stream x2 paral.: dua stream, satu model dengan num_workers=2, dua thread.
                      Pembanding: apakah paralel di GPU lebih baik dari serial?

Cara pakai:
    python -m bench.rtf_bench                       # semua config, semua WAV di audio_dir
    python -m bench.rtf_bench --only small/cuda/float16 --max-audio-sec 30

Output:
    bench/results/rtf_<timestamp>.csv  (satu baris per run)
    bench/results/rtf_<timestamp>.md   (tabel ringkasan + info mesin)

Catatan kejujuran data: angka hanya berasal dari run script ini. Jalankan dengan laptop
di-charge dan power mode "Best performance" (kondisi charger ikut dicatat otomatis).
"""

from __future__ import annotations

import argparse
import csv
import gc
import platform
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil

# Harus sebelum import faster_whisper supaya DLL CUDA dari pip ditemukan.
from app.asr.cuda_dll import register_cuda_dlls

register_cuda_dlls()

import ctranslate2  # noqa: E402
import faster_whisper  # noqa: E402
from faster_whisper import WhisperModel, decode_audio  # noqa: E402

from app.config import load_config, resolve_path  # noqa: E402
from app.metrics.rtf import CallTiming, summarize_calls  # noqa: E402
from bench.schedule import streaming_windows  # noqa: E402

SR = 16000


# ---------------------------------------------------------------------------
# Pemantau memori: polling di thread terpisah supaya puncak (peak) tertangkap.
# ---------------------------------------------------------------------------
class MemoryMonitor:
    """Mencatat puncak RAM proses dan VRAM GPU selama blok `with` berjalan.

    VRAM dibaca lewat NVML (memori terpakai di seluruh GPU), jadi baseline diukur
    sebelum model dimuat dan yang dilaporkan adalah selisihnya terhadap baseline.
    """

    def __init__(self, interval_sec: float = 0.05) -> None:
        self.interval = interval_sec
        self.peak_rss_mb = 0.0
        self.peak_vram_mb = 0.0
        self.baseline_vram_mb = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc = psutil.Process()
        self._nvml_handle: Any = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.baseline_vram_mb = self._vram_mb()
        except Exception:
            self._nvml = None

    def _vram_mb(self) -> float:
        if self._nvml_handle is None:
            return 0.0
        return self._nvml.nvmlDeviceGetMemoryInfo(self._nvml_handle).used / 2**20

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.peak_rss_mb = max(self.peak_rss_mb, self._proc.memory_info().rss / 2**20)
            self.peak_vram_mb = max(self.peak_vram_mb, self._vram_mb())
            time.sleep(self.interval)

    def __enter__(self) -> "MemoryMonitor":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join()

    @property
    def vram_delta_mb(self) -> float:
        return max(0.0, self.peak_vram_mb - self.baseline_vram_mb)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def run_inference(
    model: WhisperModel,
    audio: np.ndarray,
    language: str | None,
    beam_size: int,
    word_timestamps: bool,
) -> float:
    """Jalankan transcribe dan kembalikan waktu wall-clock (detik).

    PENTING: `model.transcribe` mengembalikan generator (lazy). Decoding baru benar-benar
    terjadi saat segmen diiterasi, jadi `list(segments)` wajib ada di dalam pengukuran
    waktu. Tanpa itu, waktunya terlihat hampir nol.
    """
    t0 = time.perf_counter()
    segments, _info = model.transcribe(
        audio,
        language=language,
        beam_size=beam_size,
        word_timestamps=word_timestamps,
        condition_on_previous_text=False,
        vad_filter=False,  # VAD diuji terpisah di P2; benchmark mengukur beban terburuk (semua audio = speech)
    )
    list(segments)
    return time.perf_counter() - t0


def simulate_stream(
    model: WhisperModel,
    audio: np.ndarray,
    stream_idx: int,
    cfg: dict[str, Any],
) -> list[CallTiming]:
    """Simulasikan beban OnlineProcessor pada satu stream (tanpa sleep real-time).

    Tidak perlu menunggu real-time: yang diukur adalah waktu compute per step, lalu
    dibandingkan dengan durasi audio (RTF_stream). Word timestamps dinyalakan karena
    LocalAgreement membutuhkannya, dan itu menambah biaya.
    """
    windows = streaming_windows(
        total_sec=len(audio) / SR,
        step_sec=cfg["streaming"]["min_chunk_sec"],
        trim_sec=cfg["streaming"]["buffer_trim_sec"],
        keep_sec=cfg["bench"]["trim_keep_sec"],
    )
    timings: list[CallTiming] = []
    for w in windows:
        chunk = audio[int(w.start_sec * SR): int(w.end_sec * SR)]
        infer = run_inference(model, chunk, cfg["asr"]["language"], cfg["asr"]["beam_size"], True)
        timings.append(CallTiming(stream_idx, w.length_sec, w.new_audio_sec, infer))
    return timings


def simulate_two_streams_serial(
    model: WhisperModel, audio_a: np.ndarray, audio_b: np.ndarray, cfg: dict[str, Any]
) -> list[CallTiming]:
    """Dua stream bergantian (round-robin) pada satu worker, sesuai scheduler desain §4.3.

    Urutan step disisipkan A0, B0, A1, B1, ... seperti scheduler round-robin.
    """
    step = cfg["streaming"]["min_chunk_sec"]
    trim = cfg["streaming"]["buffer_trim_sec"]
    keep = cfg["bench"]["trim_keep_sec"]
    wa = streaming_windows(len(audio_a) / SR, step, trim, keep)
    wb = streaming_windows(len(audio_b) / SR, step, trim, keep)
    timings: list[CallTiming] = []
    for i in range(max(len(wa), len(wb))):
        for idx, (wins, audio) in enumerate(((wa, audio_a), (wb, audio_b))):
            if i < len(wins):
                w = wins[i]
                chunk = audio[int(w.start_sec * SR): int(w.end_sec * SR)]
                infer = run_inference(model, chunk, cfg["asr"]["language"], cfg["asr"]["beam_size"], True)
                timings.append(CallTiming(idx, w.length_sec, w.new_audio_sec, infer))
    return timings


def simulate_two_streams_parallel(
    model: WhisperModel, audio_a: np.ndarray, audio_b: np.ndarray, cfg: dict[str, Any]
) -> tuple[list[CallTiming], float]:
    """Dua stream di dua thread pada satu model (num_workers=2).

    Waktu inference per panggilan tumpang tindih, jadi menjumlahkannya tidak
    mencerminkan beban sebenarnya. Untuk mode ini RTF_stream dihitung dari waktu
    wall-clock total, yang dikembalikan sebagai nilai kedua.
    """
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(simulate_stream, model, audio_a, 0, cfg)
        fb = ex.submit(simulate_stream, model, audio_b, 1, cfg)
        timings = fa.result() + fb.result()
    return timings, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Info mesin (wajib dicatat; angka hanya berlaku untuk mesin ini)
# ---------------------------------------------------------------------------
def machine_info() -> dict[str, str]:
    """Kumpulkan identitas mesin & versi library untuk dicatat bersama hasil."""
    gpu = "none"
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(h)
        gpu = name.decode() if isinstance(name, bytes) else name
        gpu += f" ({pynvml.nvmlDeviceGetMemoryInfo(h).total / 2**30:.1f} GB)"
    except Exception:
        pass
    battery = psutil.sensors_battery()
    return {
        "cpu": platform.processor() or platform.machine(),
        "cpu_threads": str(psutil.cpu_count(logical=True)),
        "ram_gb": f"{psutil.virtual_memory().total / 2**30:.1f}",
        "gpu": gpu,
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": sys.version.split()[0],
        "faster_whisper": faster_whisper.__version__,
        "ctranslate2": ctranslate2.__version__,
        "power_plugged": "unknown" if battery is None else str(battery.power_plugged),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def load_audio_files(audio_dir: Path, max_sec: float) -> list[tuple[str, np.ndarray]]:
    """Muat semua file audio di folder, di-decode ke 16 kHz mono float32.

    `decode_audio` dari faster-whisper (memakai PyAV) sudah melakukan downmix + resample,
    jadi format asli (48 kHz stereo, mp3, m4a) tidak masalah.
    """
    exts = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus"}
    files = sorted(p for p in audio_dir.iterdir() if p.suffix.lower() in exts)
    out = []
    for p in files:
        audio = decode_audio(str(p), sampling_rate=SR)
        out.append((p.name, audio[: int(max_sec * SR)]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="path config.yaml (default: root project)")
    parser.add_argument("--only", default=None, help="filter satu kombinasi, format model/device/compute_type")
    parser.add_argument("--max-audio-sec", type=float, default=None, help="override bench.max_audio_sec")
    parser.add_argument("--skip-parallel", action="store_true", help="lewati mode 2 stream paralel")
    parser.add_argument("--audio-dir", default=None, help="override bench.audio_dir")
    parser.add_argument("--results-dir", default=None, help="override bench.results_dir")
    args = parser.parse_args()

    cfg = load_config(args.config)
    bcfg = cfg["bench"]
    max_sec = args.max_audio_sec or bcfg["max_audio_sec"]
    audio_dir = resolve_path(args.audio_dir or bcfg["audio_dir"])
    files = load_audio_files(audio_dir, max_sec)
    if not files:
        sys.exit(f"Tidak ada file audio di {audio_dir}. Taruh WAV uji di sana dulu.")

    # Dua stream memakai file berbeda jika ada; kalau hanya satu file, stream kedua
    # memakai audio yang sama digeser setengah durasi (beban compute setara).
    audio_a = files[0][1]
    if len(files) > 1:
        audio_b = files[1][1]
    else:
        audio_b = np.roll(audio_a, len(audio_a) // 2)
    n = min(len(audio_a), len(audio_b))
    audio_a, audio_b = audio_a[:n], audio_b[:n]
    audio_sec = n / SR

    info = machine_info()
    print("Mesin:", info)
    print(f"Audio: {[f for f, _ in files]} -> {audio_sec:.1f} s per stream")

    results_dir = resolve_path(args.results_dir or bcfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    rows: list[dict[str, Any]] = []

    for c in bcfg["configs"]:
        key = f"{c['model_size']}/{c['device']}/{c['compute_type']}"
        if args.only and args.only != key:
            continue
        print(f"\n=== {key} ===")
        try:
            with MemoryMonitor() as mon:
                t0 = time.perf_counter()
                model = WhisperModel(
                    c["model_size"],
                    device=c["device"],
                    compute_type=c["compute_type"],
                    download_root=str(resolve_path(cfg["asr"]["model_dir"])),
                    num_workers=2,  # dibutuhkan mode paralel; tidak mempengaruhi mode serial
                )
                load_sec = time.perf_counter() - t0
                # Warm-up: panggilan pertama di GPU menanggung inisialisasi CUDA/cuDNN.
                run_inference(model, audio_a[: 5 * SR], cfg["asr"]["language"], cfg["asr"]["beam_size"], True)

                runs: list[tuple[str, dict[str, float]]] = []

                t_file = run_inference(model, audio_a, cfg["asr"]["language"], cfg["asr"]["beam_size"], False)
                runs.append(("file", {"rtf_call_mean": t_file / audio_sec, "rtf_stream": float("nan"),
                                      "infer_ms_p50": t_file * 1000, "infer_ms_p95": t_file * 1000,
                                      "infer_ms_max": t_file * 1000, "rtf_call_p95": t_file / audio_sec,
                                      "n_calls": 1.0}))
                print(f"  file           RTF={t_file / audio_sec:.3f}")

                t1 = simulate_stream(model, audio_a, 0, cfg)
                runs.append(("stream_x1", summarize_calls(t1, audio_sec)))
                print(f"  stream x1      RTF_stream={runs[-1][1]['rtf_stream']:.3f}")

                t2 = simulate_two_streams_serial(model, audio_a, audio_b, cfg)
                runs.append(("stream_x2_serial", summarize_calls(t2, audio_sec)))
                print(f"  stream x2 ser  RTF_stream={runs[-1][1]['rtf_stream']:.3f}")

                if not args.skip_parallel:
                    t3, wall = simulate_two_streams_parallel(model, audio_a, audio_b, cfg)
                    s3 = summarize_calls(t3, audio_sec)
                    s3["rtf_stream"] = wall / audio_sec  # pakai wall-clock, lihat docstring
                    runs.append(("stream_x2_parallel", s3))
                    print(f"  stream x2 par  RTF_stream={s3['rtf_stream']:.3f}")

            for mode, s in runs:
                rows.append({
                    "timestamp": stamp, "model": c["model_size"], "device": c["device"],
                    "compute_type": c["compute_type"], "mode": mode, "audio_sec": round(audio_sec, 2),
                    "language": cfg["asr"]["language"], "beam_size": cfg["asr"]["beam_size"],
                    "min_chunk_sec": cfg["streaming"]["min_chunk_sec"],
                    "buffer_trim_sec": cfg["streaming"]["buffer_trim_sec"],
                    "load_sec": round(load_sec, 2),
                    "peak_rss_mb": round(mon.peak_rss_mb), "peak_vram_delta_mb": round(mon.vram_delta_mb),
                    **{k: round(v, 4) for k, v in s.items()},
                    **info,
                })
        except Exception as e:  # satu config gagal (mis. OOM) tidak boleh menghentikan yang lain
            print(f"  GAGAL: {type(e).__name__}: {e}")
            rows.append({"timestamp": stamp, "model": c["model_size"], "device": c["device"],
                         "compute_type": c["compute_type"], "mode": "ERROR", "error": f"{type(e).__name__}: {e}",
                         **info})
        finally:
            model = None  # noqa: F841 - lepaskan VRAM sebelum config berikutnya
            gc.collect()

    write_outputs(rows, results_dir / f"rtf_{stamp}.csv", results_dir / f"rtf_{stamp}.md", info, files, audio_sec)


def write_outputs(
    rows: list[dict[str, Any]], csv_path: Path, md_path: Path,
    info: dict[str, str], files: list[tuple[str, np.ndarray]], audio_sec: float,
) -> None:
    """Simpan CSV mentah + ringkasan Markdown."""
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    lines = [
        f"# Hasil benchmark RTF: {rows[0]['timestamp'] if rows else ''}",
        "",
        "Dihasilkan otomatis oleh `bench/rtf_bench.py`. Angka hanya berlaku untuk mesin di bawah.",
        "",
        "## Mesin",
        *[f"- **{k}:** {v}" for k, v in info.items()],
        f"- **audio:** {', '.join(n for n, _ in files)} ({audio_sec:.1f} s per stream)",
        "",
        "## Ringkasan",
        "",
        "| model | device | compute | mode | RTF_call mean | RTF_stream | infer p95 (ms) | VRAM Δ (MB) | RAM peak (MB) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r.get("mode") == "ERROR":
            lines.append(f"| {r['model']} | {r['device']} | {r['compute_type']} | ERROR | {r['error']} | | | | |")
            continue
        rs = r["rtf_stream"]
        rs_txt = "-" if rs != rs else (f"**{rs:.3f}**" if rs < 1 else f"{rs:.3f} ⚠")
        lines.append(
            f"| {r['model']} | {r['device']} | {r['compute_type']} | {r['mode']} | {r['rtf_call_mean']:.3f} "
            f"| {rs_txt} | {r['infer_ms_p95']:.0f} | {r['peak_vram_delta_mb']} | {r['peak_rss_mb']} |"
        )
    lines += [
        "",
        "**Cara baca:** RTF_stream < 1 berarti masih real-time (tebal). ⚠ = tertinggal.",
        "`infer p95` = komponen inference pada latency tentative (belum termasuk menunggu chunk & antrian).",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nCSV : {csv_path}\nMD  : {md_path}")


if __name__ == "__main__":
    main()
