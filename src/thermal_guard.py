#!/usr/bin/env python3
"""Project thermal working policy for long GPU inference (read-only sensors).

Does NOT change power limits, fan curves, or OS thermal protections.
Temperatures are a cautious project policy, not a hardware redesign.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

# Project policy thresholds (°C)
WARN_C = 83.0
PAUSE_C = 85.0
RESUME_C = 60.0
# Some laptops idle above 60°C ambient; allow approximate cool resume when
# temperature has been stably below PAUSE and at/under this plateau for a while.
RESUME_AMBIENT_PLATEAU_C = 72.0
RESUME_PLATEAU_SECONDS = 180.0
EMERGENCY_C = 90.0
POLL_SECONDS = 10.0
SUSTAINED_PAUSE_SAMPLES = 2  # consecutive above PAUSE_C → pause at boundary
MAX_RESUME_FAILURES = 5
MAX_COOLDOWN_WAIT_SECONDS = 45 * 60


class ThermalPolicyError(RuntimeError):
    """Unrecoverable thermal / sensor policy failure."""


@dataclass
class ThermalSample:
    celsius: float | None
    ok: bool
    source: str
    detail: str = ""
    ts: float = field(default_factory=time.time)


class TemperatureSource:
    def read(self) -> ThermalSample:
        raise NotImplementedError


class NvidiaSmiTemperatureSource(TemperatureSource):
    def read(self) -> ThermalSample:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode != 0:
                return ThermalSample(
                    None,
                    False,
                    "nvidia-smi",
                    detail=f"rc={proc.returncode}:{proc.stderr.strip()[:200]}",
                )
            line = (proc.stdout or "").strip().splitlines()
            if not line:
                return ThermalSample(None, False, "nvidia-smi", detail="empty")
            val = float(line[0].strip())
            if not math.isfinite(val) or val < 0.0 or val > 120.0:
                return ThermalSample(
                    None,
                    False,
                    "nvidia-smi",
                    detail=f"implausible_or_non_finite:{val!r}",
                )
            return ThermalSample(val, True, "nvidia-smi")
        except FileNotFoundError:
            return ThermalSample(None, False, "nvidia-smi", detail="not_found")
        except Exception as exc:  # noqa: BLE001
            return ThermalSample(
                None, False, "nvidia-smi", detail=f"{type(exc).__name__}:{exc}"
            )


class SyntheticTemperatureSource(TemperatureSource):
    """Deterministic scripted temperatures for unit tests."""

    def __init__(self, values: list[float | None]) -> None:
        self._values = list(values)
        self._i = 0

    def read(self) -> ThermalSample:
        if self._i >= len(self._values):
            val = self._values[-1] if self._values else None
        else:
            val = self._values[self._i]
            self._i += 1
        if val is None:
            return ThermalSample(None, False, "synthetic", detail="unreadable")
        return ThermalSample(float(val), True, "synthetic")


@dataclass
class ThermalDecision:
    action: str  # continue | warn | pause_boundary | emergency_stop | wait_cooldown
    celsius: float | None
    reason: str


class ThermalGuard:
    def __init__(
        self,
        source: TemperatureSource | None = None,
        *,
        poll_seconds: float = POLL_SECONDS,
        log_fn: Callable[[str], None] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        time_fn: Callable[[], float] | None = None,
        max_resume_failures: int = MAX_RESUME_FAILURES,
        max_cooldown_wait_seconds: float = MAX_COOLDOWN_WAIT_SECONDS,
    ) -> None:
        self.source = source or NvidiaSmiTemperatureSource()
        self.poll_seconds = poll_seconds
        self.log = log_fn or (lambda m: None)
        self.sleep = sleep_fn or time.sleep
        self.time = time_fn or time.time
        self.max_resume_failures = max_resume_failures
        self.max_cooldown_wait_seconds = max_cooldown_wait_seconds
        self._last_poll = 0.0
        self._last_sample: ThermalSample | None = None
        self._last_sample_id: int = 0
        self._streak_sample_id: int | None = None
        self._above_pause_streak = 0
        self._warned = False
        self.resume_failures = 0
        self.history: list[dict] = []
        self._lock = threading.Lock()

    def poll(self, *, force: bool = False) -> ThermalSample:
        now = self.time()
        with self._lock:
            if (
                not force
                and self._last_sample is not None
                and (now - self._last_poll) < self.poll_seconds
            ):
                return self._last_sample
            sample = self.source.read()
            self._last_sample_id += 1
            sample_id = self._last_sample_id
            self._poll_sample_id = sample_id
            self._last_sample = sample
            self._last_poll = now
            self.history.append(
                {
                    "ts": now,
                    "celsius": sample.celsius,
                    "ok": sample.ok,
                    "source": sample.source,
                    "detail": sample.detail,
                    "sample_id": sample_id,
                }
            )
            if len(self.history) > 500:
                self.history = self.history[-500:]
            return sample

    def evaluate(self, sample: ThermalSample | None = None) -> ThermalDecision:
        if sample is None:
            sample = self.poll()
            sample_id = getattr(self, "_poll_sample_id", None)
        else:
            # Caller-supplied sample: treat as distinct only if newly polled id matches
            sample_id = getattr(self, "_poll_sample_id", None)
            if sample is self._last_sample:
                sample_id = getattr(self, "_poll_sample_id", None)
            else:
                # External sample object: assign a unique id so repeats of evaluate(same)
                # without a new poll do not advance streak.
                if not hasattr(sample, "_eval_token"):
                    self._last_sample_id += 1
                    object.__setattr__(sample, "_eval_token", self._last_sample_id)
                sample_id = getattr(sample, "_eval_token")
        if not sample.ok or sample.celsius is None:
            self._above_pause_streak = 0
            self._streak_sample_id = None
            return ThermalDecision(
                "pause_boundary",
                None,
                f"sensor_unreadable:{sample.source}:{sample.detail}",
            )
        t = float(sample.celsius)
        if not math.isfinite(t) or t < 0.0 or t > 120.0:
            self._above_pause_streak = 0
            self._streak_sample_id = None
            return ThermalDecision(
                "pause_boundary",
                None,
                f"sensor_implausible_or_non_finite:{sample.source}:temp={t!r}",
            )
        if t >= EMERGENCY_C:
            self._above_pause_streak = 0
            self._streak_sample_id = None
            return ThermalDecision(
                "emergency_stop", t, f"emergency_temp>={EMERGENCY_C}"
            )
        if t >= PAUSE_C:
            # Only distinct sensor samples advance the sustained streak (A4-10).
            if sample_id is None or sample_id != self._streak_sample_id:
                self._above_pause_streak += 1
                self._streak_sample_id = sample_id
            if self._above_pause_streak >= SUSTAINED_PAUSE_SAMPLES:
                return ThermalDecision(
                    "pause_boundary",
                    t,
                    f"sustained_temp>={PAUSE_C}_samples={self._above_pause_streak}",
                )
            return ThermalDecision(
                "warn",
                t,
                f"approaching_pause temp={t} streak={self._above_pause_streak}",
            )
        self._above_pause_streak = 0
        self._streak_sample_id = None
        if t >= WARN_C:
            if not self._warned:
                self._warned = True
                self.log(f"THERMAL_WARN temp_c={t}")
            return ThermalDecision("warn", t, f"warn_temp>={WARN_C}")
        self._warned = False
        return ThermalDecision("continue", t, "ok")

    def check_batch_boundary(self, *, force: bool = False) -> ThermalDecision:
        """Poll with cadence unless force=True; streak uses distinct sample ids.

        Avoids per-batch nvidia-smi storms while preventing cached-sample streak
        inflation (A4-10).
        """
        return self.evaluate(self.poll(force=force))

    def wait_until_cool(
        self,
        *,
        target_c: float = RESUME_C,
        abort_check: Callable[[], bool] | None = None,
    ) -> ThermalDecision:
        """Block until temperature <= target_c or ambient plateau cool policy."""
        t0 = self.time()
        plateau_start: float | None = None
        while True:
            if abort_check and abort_check():
                return ThermalDecision("pause_boundary", None, "abort_check")
            sample = self.poll(force=True)
            if not sample.ok or sample.celsius is None:
                self.resume_failures += 1
                plateau_start = None
                self.log(
                    f"THERMAL_SENSOR_FAIL during cooldown failures={self.resume_failures}"
                )
                if self.resume_failures >= self.max_resume_failures:
                    raise ThermalPolicyError(
                        f"resume_loop_blocked:sensor_failures={self.resume_failures}"
                    )
                self.sleep(self.poll_seconds)
                continue
            t = float(sample.celsius)
            if not math.isfinite(t) or t < 0.0 or t > 120.0:
                self.resume_failures += 1
                plateau_start = None
                self.log(
                    f"THERMAL_SENSOR_IMPLAUSIBLE during cooldown failures={self.resume_failures}"
                )
                if self.resume_failures >= self.max_resume_failures:
                    raise ThermalPolicyError(
                        f"resume_loop_blocked:sensor_implausible={self.resume_failures}"
                    )
                self.sleep(self.poll_seconds)
                continue
            if t >= EMERGENCY_C:
                raise ThermalPolicyError(f"emergency_during_cooldown:{t}")
            if t <= target_c:
                self.resume_failures = 0
                self.log(f"THERMAL_COOL_OK temp_c={t} target<={target_c}")
                return ThermalDecision("continue", t, "cooled")
            # Ambient-limited approximate cool: stable under plateau and below pause.
            if t < PAUSE_C and t <= RESUME_AMBIENT_PLATEAU_C:
                if plateau_start is None:
                    plateau_start = self.time()
                elif (self.time() - plateau_start) >= RESUME_PLATEAU_SECONDS:
                    self.resume_failures = 0
                    self.log(
                        f"THERMAL_COOL_OK_AMBIENT_PLATEAU temp_c={t} "
                        f"plateau<={RESUME_AMBIENT_PLATEAU_C} "
                        f"ideal_target<={target_c}"
                    )
                    return ThermalDecision(
                        "continue",
                        t,
                        "cooled_ambient_plateau",
                    )
            else:
                plateau_start = None
            elapsed = self.time() - t0
            if elapsed > self.max_cooldown_wait_seconds:
                self.resume_failures += 1
                if self.resume_failures >= self.max_resume_failures:
                    raise ThermalPolicyError(
                        f"resume_loop_blocked:cooldown_timeout failures={self.resume_failures}"
                    )
                return ThermalDecision(
                    "pause_boundary",
                    t,
                    f"cooldown_timeout_elapsed={elapsed:.0f}",
                )
            self.log(f"THERMAL_WAIT temp_c={t} target<={target_c} elapsed_s={elapsed:.0f}")
            self.sleep(self.poll_seconds)

    def auto_handle_boundary(self, decision: ThermalDecision) -> str:
        """
        Returns:
          continue | paused | blocked
        May wait for cooldown and then continue.
        """
        if decision.action == "continue" or decision.action == "warn":
            return "continue"
        if decision.action == "emergency_stop":
            self.log(f"THERMAL_EMERGENCY {decision.reason} temp={decision.celsius}")
            return "paused"
        # pause_boundary: wait for cool then resume, or fail
        self.log(f"THERMAL_PAUSE {decision.reason} temp={decision.celsius}")
        try:
            cooled = self.wait_until_cool(target_c=RESUME_C)
            if cooled.action == "continue":
                self.log("THERMAL_AUTO_RESUME")
                return "continue"
            return "paused"
        except ThermalPolicyError as exc:
            self.log(f"THERMAL_BLOCKED {exc}")
            return "blocked"

    def snapshot(self) -> dict:
        sample = self._last_sample
        return {
            "policy": {
                "warn_c": WARN_C,
                "pause_c": PAUSE_C,
                "resume_c": RESUME_C,
                "resume_ambient_plateau_c": RESUME_AMBIENT_PLATEAU_C,
                "resume_plateau_seconds": RESUME_PLATEAU_SECONDS,
                "emergency_c": EMERGENCY_C,
                "poll_seconds": self.poll_seconds,
                "sustained_pause_samples": SUSTAINED_PAUSE_SAMPLES,
                "note": "Project caution policy; does not alter firmware/OS thermal controls.",
            },
            "last_sample": None
            if sample is None
            else {
                "celsius": sample.celsius,
                "ok": sample.ok,
                "source": sample.source,
                "detail": sample.detail,
            },
            "resume_failures": self.resume_failures,
            "history_tail": self.history[-20:],
        }


def acquire_runner_lock(lock_path: Path, *, pid: int | None = None) -> dict:
    """Single-runner lock. Stale lock removed if PID is dead."""
    pid = pid or os.getpid()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.is_file():
        try:
            prev = json.loads(lock_path.read_text(encoding="utf-8"))
            prev_pid = int(prev.get("pid", -1))
        except Exception:
            prev_pid = -1
            prev = {}
        if prev_pid > 0 and _pid_alive(prev_pid):
            raise ThermalPolicyError(
                f"another_runner_active pid={prev_pid} lock={lock_path}"
            )
        # stale
        lock_path.unlink(missing_ok=True)
    payload = {"pid": pid, "started_at": time.time()}
    tmp = lock_path.with_suffix(".lock.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(lock_path)
    return payload


def release_runner_lock(lock_path: Path, *, pid: int | None = None) -> None:
    pid = pid or os.getpid()
    if not lock_path.is_file():
        return
    try:
        prev = json.loads(lock_path.read_text(encoding="utf-8"))
        if int(prev.get("pid", -1)) == pid:
            lock_path.unlink(missing_ok=True)
    except Exception:
        pass


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            SYNCHRONIZE = 0x00100000
            handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, pid)
            if handle:
                ctypes.windll.kernel32.CloseHandle(handle)
                return True
            return False
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False
