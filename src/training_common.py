#!/usr/bin/env python3
"""Shared training utilities: seeds, disk/RAM guards, fingerprints, manifests."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# Project working headroom on C: (not an OS hard requirement).
MIN_FREE_BYTES_C = 8 * 1024 * 1024 * 1024
SPLIT_SEED = 42


class ResourceGuardError(RuntimeError):
    """Raised when disk/RAM/GPU budget would be exceeded."""


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(obj: Any) -> str:
    blob = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def set_global_seeds(seed: int = SPLIT_SEED) -> dict:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception as exc:  # noqa: BLE001
        return {"seed": seed, "numpy": f"unavailable:{type(exc).__name__}"}
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        return {"seed": seed, "numpy": True, "torch": True, "cuda": torch.cuda.is_available()}
    except Exception:
        return {"seed": seed, "numpy": True, "torch": False}


def disk_free_bytes(path: Path | None = None) -> int:
    """Free bytes for the volume containing path.

    Prefer Win32 GetDiskFreeSpaceExW on Windows: shutil.disk_usage has been
    observed to trigger STATUS_ACCESS_VIOLATION under Cursor's shell harness.
    """
    target = path or project_root()
    if os.name == "nt":
        try:
            import ctypes

            free = ctypes.c_ulonglong(0)
            total = ctypes.c_ulonglong(0)
            # Use drive root of target (e.g. C:\\)
            root = os.path.splitdrive(str(Path(target).resolve()))[0] + "\\"
            ok = ctypes.windll.kernel32.GetDiskFreeSpaceExW(
                ctypes.c_wchar_p(root),
                None,
                ctypes.byref(total),
                ctypes.byref(free),
            )
            if ok:
                return int(free.value)
        except Exception:
            pass
    usage = shutil.disk_usage(str(target))
    return int(usage.free)


def assert_disk_headroom(
    *,
    root: Path | None = None,
    upcoming_write_bytes: int = 0,
    min_free: int = MIN_FREE_BYTES_C,
) -> dict:
    """Ensure C: keeps min_free after planned write (account for temp coexistence)."""
    root = root or project_root()
    free = disk_free_bytes(root)
    # New + old checkpoint may coexist briefly → budget 2x upcoming.
    needed = max(0, int(upcoming_write_bytes) * 2)
    remaining_after = free - needed
    if remaining_after < min_free:
        raise ResourceGuardError(
            f"disk_headroom_insufficient free={free} needed={needed} "
            f"min_free={min_free} remaining_after={remaining_after}"
        )
    return {
        "ok": True,
        "free_bytes": free,
        "upcoming_write_bytes": upcoming_write_bytes,
        "budgeted_coexistence_bytes": needed,
        "min_free_bytes": min_free,
        "remaining_after_budget": remaining_after,
    }


def rss_bytes() -> int | None:
    try:
        import psutil  # type: ignore

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        pass
    # Windows fallback via ctypes
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            GetCurrentProcess = ctypes.windll.kernel32.GetCurrentProcess
            GetProcessMemoryInfo = ctypes.windll.psapi.GetProcessMemoryInfo
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if GetProcessMemoryInfo(GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return int(counters.WorkingSetSize)
        except Exception:
            return None
    return None


class PeakTracker:
    def __init__(self) -> None:
        self.peak_rss: int | None = rss_bytes()
        self.samples: list[dict] = []

    def sample(self, label: str = "") -> dict:
        rss = rss_bytes()
        if rss is not None and (self.peak_rss is None or rss > self.peak_rss):
            self.peak_rss = rss
        row = {
            "label": label,
            "rss_bytes": rss,
            "disk_free_bytes": disk_free_bytes(),
            "ts": time.time(),
        }
        # Keep sample count bounded
        if len(self.samples) < 500:
            self.samples.append(row)
        return row

    def summary(self) -> dict:
        return {
            "peak_rss_bytes": self.peak_rss,
            "sample_count": len(self.samples),
            "last": self.samples[-1] if self.samples else None,
        }


def gpu_memory_snapshot() -> dict:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"cuda": False}
        props = torch.cuda.get_device_properties(0)
        return {
            "cuda": True,
            "device_name": torch.cuda.get_device_name(0),
            "total_memory_bytes": int(props.total_memory),
            "allocated_bytes": int(torch.cuda.memory_allocated(0)),
            "reserved_bytes": int(torch.cuda.memory_reserved(0)),
            "max_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
            "max_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
        }
    except Exception as exc:  # noqa: BLE001
        return {"cuda": False, "error": type(exc).__name__}


def environment_fingerprint(root: Path | None = None) -> dict:
    root = root or project_root()
    import evidence as ev

    fps = ev.source_and_tests_fingerprints(root)
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "source_fingerprint": fps["source_fingerprint"],
        "tests_fingerprint": fps["tests_fingerprint"],
        "captured_at_utc": utc_now(),
    }
    try:
        import sklearn

        info["sklearn"] = sklearn.__version__
    except Exception:
        info["sklearn"] = None
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:
        info["torch"] = None
        info["cuda_available"] = False
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except Exception:
        info["transformers"] = None
    return info


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def safe_rotate_checkpoint(
    *,
    new_path: Path,
    previous_path: Path | None,
    verify_sha256: str | None = None,
) -> dict:
    """Keep previous until new file exists and optional hash matches."""
    if not new_path.is_file():
        raise ResourceGuardError(f"new_checkpoint_missing:{new_path}")
    actual = sha256_file(new_path)
    if verify_sha256 is not None and actual != verify_sha256:
        raise ResourceGuardError("new_checkpoint_hash_mismatch")
    removed = None
    if previous_path is not None and previous_path.is_file():
        if previous_path.resolve() != new_path.resolve():
            previous_path.unlink()
            removed = str(previous_path)
    return {"ok": True, "kept": str(new_path), "removed_previous": removed, "sha256": actual}


def file_size(path: Path) -> int:
    return int(path.stat().st_size) if path.is_file() else 0
