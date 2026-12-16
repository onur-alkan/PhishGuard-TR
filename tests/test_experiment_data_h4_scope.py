#!/usr/bin/env python3
"""H4 materialization scope helpers (no raw CSV required)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import experiment_data as ed  # noqa: E402
import input_policy as ip  # noqa: E402
import leakage_policy as lp  # noqa: E402


def _fake_record(rid: int, text: str, label: str = "legitimate") -> lp.PolicyRecord:
    return lp.PolicyRecord(
        global_idx=rid,
        source_file="legitimate.csv",
        row_index=rid,
        label=label,
        sector="Education",
        exact_text=text,
        normalized_text=text.casefold(),
        metadata={},
        sector_raw="Education",
    )


class H4ScopeHelpersTest(unittest.TestCase):
    def test_materialize_h4_texts_for_ids(self) -> None:
        recs = {
            1: _fake_record(1, "Visit http://evil.example now"),
            2: _fake_record(2, "plain mail", label="phishing"),
        }
        out = ed.materialize_h4_texts_for_ids(recs, [1, 2])
        self.assertEqual(set(out.keys()), {1, 2})
        self.assertEqual(out[1], ip.apply_h4_safe(recs[1].exact_text))
        self.assertEqual(out[2], ip.apply_h4_safe(recs[2].exact_text))

    def test_retain_only_ids_in_h4_cache(self) -> None:
        universe = {"h4_texts": {1: "a", 2: "b", 3: "c"}}
        ed.retain_only_ids_in_h4_cache(universe, {1, 3})
        self.assertEqual(universe["h4_texts"], {1: "a", 3: "c"})

    def test_empty_materialize_ids(self) -> None:
        by_id = {1: _fake_record(1, "x")}
        self.assertEqual(ed.materialize_h4_texts_for_ids(by_id, []), {})


def _raw_present() -> bool:
    raw = ROOT / "data" / "raw"
    return (raw / "legitimate.csv").is_file() and (raw / "phishing.csv").is_file()


@unittest.skipUnless(_raw_present(), "raw CSV missing")
class H4UniverseMaterializeFlagTest(unittest.TestCase):
    def test_build_independent_universe_materialize_h4_false(self) -> None:
        u = ed.build_independent_universe(ROOT, materialize_h4=False)
        self.assertEqual(u["h4_texts"], {})
        self.assertIsNone(u["h4_model_input_fingerprint"])
        self.assertIn("h4_model_input_fingerprint_note", u)


if __name__ == "__main__":
    unittest.main()