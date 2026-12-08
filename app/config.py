"""Loader untuk `config.yaml`.

Kenapa satu file YAML dan bukan konstanta di kode: semua parameter (ukuran model,
bahasa, chunk size, threshold) adalah variabel eksperimen. Dengan satu file, setiap run
eksperimen cukup mencatat config yang dipakai, dan tidak ada nilai yang "tersembunyi"
di dalam kode.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Baca config YAML dan kembalikan sebagai dict.

    Args:
        path: lokasi file config. Default `config.yaml` di root project.

    Returns:
        Dict berisi seluruh section config (asr, streaming, audio, post, bench).
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config {cfg_path} kosong atau formatnya salah")
    return cfg


def resolve_path(p: str | Path) -> Path:
    """Path relatif di config dianggap relatif terhadap root project, bukan folder kerja.

    Ini supaya script bisa dijalankan dari folder mana pun tanpa salah lokasi.
    """
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path
