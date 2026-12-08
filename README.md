# LiveNotes

Aplikasi **real-time speech recognition** untuk live notes kerja kelompok online (Discord / WhatsApp Desktop / Zoom). Final project kelompok COMP6822001 Speech Recognition, Binus.

Semua inference ASR berjalan **lokal** dengan [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Tidak ada external Speech Recognition API.

> Status: **P0** (skeleton + benchmark RTF). Fase berikutnya mengikuti roadmap sprint tim.

## Setup (Windows, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt -r requirements-dev.txt
# Hanya jika laptop punya GPU NVIDIA:
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
```

Salin `.env.example` menjadi `.env`, lalu sesuaikan path-nya. Kalau drive C sempit, arahkan cache pip ke drive lain sebelum install (`$env:PIP_CACHE_DIR="D:\pip_cache"`).

## Benchmark RTF (P0)

1. Taruh 1–2 file audio percakapan (1–3 menit) di `eval/data/bench/`. Format bebas (wav/mp3/m4a), otomatis di-convert ke 16 kHz mono.
2. Colok charger, set power mode **Best performance**.
3. Jalankan:

```powershell
.\.venv\Scripts\python.exe -m bench.rtf_bench
```

Hasil: `bench/results/rtf_<waktu>.csv` dan `.md`. Model diunduh otomatis ke `models/` saat pertama dipakai.

Definisi metrik (lihat `app/metrics/rtf.py`):
- **RTF_call** = waktu inference satu panggilan ÷ panjang buffer.
- **RTF_stream** = total waktu inference ÷ durasi audio baru. Harus **< 1** dengan dua stream supaya tidak tertinggal.

## Unit test

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Struktur

| Folder | Isi |
|---|---|
| `app/` | Kode aplikasi (capture, preprocess, asr, post, store, export, metrics, web) |
| `bench/` | Benchmark RTF P0 |
| `eval/` | Pipeline evaluasi WER/latency (P5) |
| `tests/` | Unit test logic murni |
| `config.yaml` | Satu-satunya tempat parameter |

## Model yang dipakai

| Nama di config | Sumber (Hugging Face) | Isi file |
|---|---|---|
| `small` | `Systran/faster-whisper-small` | konversi CTranslate2 dari OpenAI Whisper small |
| `large-v3-turbo` | `mobiuslabsgmbh/faster-whisper-large-v3-turbo` | konversi CTranslate2 dari OpenAI Whisper large-v3-turbo |

Keduanya adalah pemetaan bawaan faster-whisper. Isinya hanya bobot model (`model.bin` format CTranslate2) dan file JSON/teks, tanpa kode yang dieksekusi.

## Sumber & lisensi pihak ketiga

- faster-whisper (MIT), CTranslate2 (MIT), OpenAI Whisper weights (MIT).
- Jika nanti mengadaptasi `ufal/whisper_streaming`, sumber dan lisensinya dicantumkan di sini dan di komentar kode.
