#!/usr/bin/env python3
"""Synthetic thermal-policy tests (no hardware mutation)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import thermal_guard as tg  # noqa: E402


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def time(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += float(dt)


class ThermalGuardSyntheticTest(unittest.TestCase):
    def test_warn_at_83(self) -> None:
        g = tg.ThermalGuard(
            tg.SyntheticTemperatureSource([70, 83]),
            poll_seconds=0,
        )
        d0 = g.evaluate(g.poll(force=True))
        self.assertEqual(d0.action, "continue")
        d1 = g.evaluate(g.poll(force=True))
        self.assertEqual(d1.action, "warn")

    def test_sustained_85_pauses(self) -> None:
        g = tg.ThermalGuard(
            tg.SyntheticTemperatureSource([85, 86]),
            poll_seconds=0,
        )
        d0 = g.evaluate(g.poll(force=True))
        self.assertEqual(d0.action, "warn")  # first sample streak=1
        d1 = g.evaluate(g.poll(force=True))
        self.assertEqual(d1.action, "pause_boundary")

    def test_emergency_90(self) -> None:
        g = tg.ThermalGuard(
            tg.SyntheticTemperatureSource([91]),
            poll_seconds=0,
        )
        d = g.evaluate(g.poll(force=True))
        self.assertEqual(d.action, "emergency_stop")

    def test_sensor_unreadable_pauses(self) -> None:
        g = tg.ThermalGuard(
            tg.SyntheticTemperatureSource([None]),
            poll_seconds=0,
        )
        d = g.evaluate(g.poll(force=True))
        self.assertEqual(d.action, "pause_boundary")
        self.assertIn("sensor_unreadable", d.reason)

    def test_auto_resume_after_cool(self) -> None:
        clock = FakeClock()
        # pause then cool to 59
        src = tg.SyntheticTemperatureSource([86, 86, 70, 59])
        logs: list[str] = []
        g = tg.ThermalGuard(
            src,
            poll_seconds=1,
            log_fn=logs.append,
            sleep_fn=clock.sleep,
            time_fn=clock.time,
        )
        d = g.evaluate(g.poll(force=True))
        self.assertEqual(d.action, "warn")
        d = g.evaluate(g.poll(force=True))
        self.assertEqual(d.action, "pause_boundary")
        result = g.auto_handle_boundary(d)
        self.assertEqual(result, "continue")
        self.assertTrue(any("THERMAL_AUTO_RESUME" in x for x in logs))

    def test_ambient_plateau_resume(self) -> None:
        clock = FakeClock()
        # Stay at 70C (above ideal 60, under plateau 72) long enough
        vals: list[float | None] = [86, 86] + [70.0] * 25
        src = tg.SyntheticTemperatureSource(vals)
        logs: list[str] = []
        g = tg.ThermalGuard(
            src,
            poll_seconds=1,
            log_fn=logs.append,
            sleep_fn=clock.sleep,
            time_fn=clock.time,
        )
        g.evaluate(g.poll(force=True))
        d = g.evaluate(g.poll(force=True))
        self.assertEqual(d.action, "pause_boundary")
        result = g.auto_handle_boundary(d)
        self.assertEqual(result, "continue")
        self.assertTrue(any("AMBIENT_PLATEAU" in x for x in logs))

    def test_resume_loop_blocked(self) -> None:
        clock = FakeClock()
        src = tg.SyntheticTemperatureSource([None, None, None])
        g = tg.ThermalGuard(
            src,
            poll_seconds=1,
            sleep_fn=clock.sleep,
            time_fn=clock.time,
            max_resume_failures=2,
            max_cooldown_wait_seconds=100,
        )
        d = tg.ThermalDecision("pause_boundary", None, "sensor_unreadable")
        with self.assertRaises(tg.ThermalPolicyError):
            # wait_until_cool raises after repeated sensor failures
            g.wait_until_cool(target_c=60)

    def test_runner_lock_single(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock = Path(td) / "runner.lock"
            tg.acquire_runner_lock(lock, pid=os_getpid())
            with self.assertRaises(tg.ThermalPolicyError):
                tg.acquire_runner_lock(lock, pid=os_getpid() + 1)
            tg.release_runner_lock(lock, pid=os_getpid())
            tg.acquire_runner_lock(lock, pid=os_getpid() + 2)
            tg.release_runner_lock(lock, pid=os_getpid() + 2)

    def test_nan_sensor_pauses(self) -> None:
        g = tg.ThermalGuard(
            tg.SyntheticTemperatureSource([float("nan")]),
            poll_seconds=0,
        )
        d = g.evaluate(g.poll(force=True))
        self.assertEqual(d.action, "pause_boundary")
        self.assertIn("non_finite", d.reason)

    def test_negative_sensor_pauses(self) -> None:
        g = tg.ThermalGuard(
            tg.SyntheticTemperatureSource([-5.0]),
            poll_seconds=0,
        )
        d = g.evaluate(g.poll(force=True))
        self.assertEqual(d.action, "pause_boundary")
        self.assertIn("implausible", d.reason)

    def test_inf_sensor_pauses(self) -> None:
        g = tg.ThermalGuard(
            tg.SyntheticTemperatureSource([float("inf")]),
            poll_seconds=0,
        )
        d = g.evaluate(g.poll(force=True))
        self.assertEqual(d.action, "pause_boundary")
        self.assertIn("non_finite", d.reason)

    def test_sustained_uses_distinct_reads(self) -> None:
        """Two forced polls advance streak; repeating same sample does not."""
        src = tg.SyntheticTemperatureSource([85.0, 86.0, 70.0])
        g = tg.ThermalGuard(src, poll_seconds=10.0)
        d0 = g.check_batch_boundary(force=True)
        self.assertEqual(d0.action, "warn")
        # Same cached sample must not inflate streak
        d_same = g.evaluate(g._last_sample)
        self.assertEqual(d_same.action, "warn")
        self.assertEqual(g._above_pause_streak, 1)
        d1 = g.check_batch_boundary(force=True)
        self.assertEqual(d1.action, "pause_boundary")

    def test_cooldown_rejects_non_finite(self) -> None:
        clock = FakeClock()
        src = tg.SyntheticTemperatureSource([float("nan"), float("nan"), float("nan")])
        g = tg.ThermalGuard(
            src,
            poll_seconds=1,
            sleep_fn=clock.sleep,
            time_fn=clock.time,
            max_resume_failures=2,
        )
        with self.assertRaises(tg.ThermalPolicyError):
            g.wait_until_cool(target_c=60.0)

    def test_plateau_breaks_on_spike(self) -> None:
        clock = FakeClock()
        # Cool toward plateau then spike above pause → plateau timer resets
        vals: list[float | None] = [86, 86] + [70.0] * 5 + [86.0] + [70.0] * 30
        logs: list[str] = []
        g = tg.ThermalGuard(
            tg.SyntheticTemperatureSource(vals),
            poll_seconds=1,
            log_fn=logs.append,
            sleep_fn=clock.sleep,
            time_fn=clock.time,
        )
        g.evaluate(g.poll(force=True))
        d = g.evaluate(g.poll(force=True))
        self.assertEqual(d.action, "pause_boundary")
        result = g.auto_handle_boundary(d)
        self.assertEqual(result, "continue")


def os_getpid() -> int:
    import os

    return os.getpid()


if __name__ == "__main__":
    unittest.main()
