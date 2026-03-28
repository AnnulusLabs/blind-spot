from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from blind_spot.core import HeuristicBlindSpotAnalyzer, load_document, parse_report


COMPLETION_DRAFT = Path("C:/Users/slows/Desktop/COMPLETION_DRAFT_v1.md")


class BlindSpotTest(unittest.TestCase):
    def test_parse_json_payload(self) -> None:
        raw = json.dumps(
            {
                "assumptions": ["Shared context is assumed."],
                "edge_cases": ["Offline mode is missing."],
                "failure_modes": ["No rollback path is described."],
                "audiences": ["New operators are missing."],
            }
        )
        report = parse_report("doc.md", raw, "test")
        self.assertEqual(report.engine, "test")
        self.assertEqual(report.assumptions[0], "Shared context is assumed.")

    def test_heuristic_analyzer_returns_all_buckets(self) -> None:
        report = HeuristicBlindSpotAnalyzer().analyze_text(
            "brief.md",
            "The system must run. It uses a model to respond quickly for the team.",
        )
        self.assertTrue(report.assumptions)
        self.assertTrue(report.edge_cases)
        self.assertTrue(report.failure_modes)
        self.assertTrue(report.audiences)

    def test_completion_draft_dogfood(self) -> None:
        if not COMPLETION_DRAFT.exists():
            self.skipTest("COMPLETION_DRAFT_v1.md is not present on this machine.")
        title, document_text = load_document(str(COMPLETION_DRAFT))
        report = HeuristicBlindSpotAnalyzer().analyze_text(title, document_text)
        self.assertTrue(report.assumptions)
        self.assertTrue(report.failure_modes)


if __name__ == "__main__":
    unittest.main()
