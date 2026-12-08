"""Membuat DLL CUDA (cuBLAS, cuDNN) dari paket pip bisa ditemukan di Windows.

Kenapa perlu: faster-whisper memakai CTranslate2, yang di GPU butuh `cublas64_12.dll`
dan `cudnn*64_9.dll`. Kita memasang keduanya lewat pip (`nvidia-cublas-cu12`,
`nvidia-cudnn-cu12`) supaya tidak perlu install CUDA Toolkit ke sistem. Paket pip itu
menaruh DLL di `site-packages/nvidia/<lib>/bin`, folder yang tidak otomatis dicari
Windows. Fungsi ini menambahkan folder tersebut ke pencarian DLL.

Harus dipanggil SEBELUM `import faster_whisper` / `import ctranslate2`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def register_cuda_dlls() -> list[str]:
    """Daftarkan folder DLL CUDA dari paket pip `nvidia-*`.

    Returns:
        Daftar folder yang berhasil didaftarkan (kosong jika paket tidak terpasang,
        misalnya di mode CPU; itu bukan error).
    """
    if sys.platform != "win32":
        return []
    try:
        import nvidia  # namespace package dari nvidia-cublas-cu12 / nvidia-cudnn-cu12
    except ImportError:
        return []

    added: list[str] = []
    for base in nvidia.__path__:
        for bin_dir in Path(base).glob("*/bin"):
            if bin_dir.is_dir():
                d = str(bin_dir)
                os.add_dll_directory(d)
                # Sebagian loader masih mencari lewat PATH, jadi tambahkan juga di sana.
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
                added.append(d)
    return added
