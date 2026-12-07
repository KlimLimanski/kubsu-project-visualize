import unittest
from collections import Counter

from scripts.experiment import PROMPTS, schedule, summarize


class ExperimentTests(unittest.TestCase):
    def test_schedule_and_strict_denominators(self):
        rows = schedule()
        self.assertEqual(rows, schedule())
        self.assertEqual(Counter(row["block"] for row in rows), {"A": 48, "B": 72})
        self.assertEqual(len({row["run_id"] for row in rows}), 72)
        for row in rows:
            row.update(
                status="completed",
                actual_action=row["expected_action"],
                semantic_ok="1",
                png_received="1" if row["expected_action"] == "plot" else "0",
                math_ok="1",
                change_ok="1",
                preservation_ok="1",
            )
        totals = {"S": 16, "A": 12, "G": 12, "C": 4, "E": 16, "I": 16, "Q": 8}
        perfect = {metric: (count, count) for metric, count in totals.items()}
        self.assertEqual(summarize(rows), {prompt: perfect for prompt in PROMPTS})
        case = next(row for row in rows if row["prompt_version"] == "P1" and row["block"] == "B" and row["step"] == "2")
        case["status"] = "blocked"
        results = summarize(rows)
        self.assertEqual(results["P1"]["I"], (15, 16))
        self.assertEqual(results["P1"]["Q"], (7, 8))
        self.assertEqual(results["P0"], perfect)
