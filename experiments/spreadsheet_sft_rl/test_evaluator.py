import tempfile
import unittest
from pathlib import Path

import openpyxl

from run_experiment import cell_refs, evaluate_workbook, split_answer_positions


class SpreadsheetEvaluatorTest(unittest.TestCase):
    def test_repairs_missing_opening_quote_in_multi_sheet_ranges(self):
        value = "OUT CAS'!A2:C1529,'OUT CAS'!E2:G586,'OUT CAS'!I2:K13,'OUT CAS'!L2:O8"
        self.assertEqual(
            split_answer_positions(value),
            [
                "'OUT CAS'!A2:C1529",
                "'OUT CAS'!E2:G586",
                "'OUT CAS'!I2:K13",
                "'OUT CAS'!L2:O8",
            ],
        )

    def test_repairs_quote_placed_after_sheet_separator(self):
        value = "'PL Recon Items!'A1:D2,'Statement Recon Items!'A1:J3"
        self.assertEqual(
            split_answer_positions(value),
            ["'PL Recon Items'!A1:D2", "'Statement Recon Items'!A1:J3"],
        )

    def test_expands_whole_column_range_to_sheet_rows(self):
        self.assertEqual(cell_refs("A:C", sheet_max_row=2, sheet_max_column=3), ["A1", "A2", "B1", "B2", "C1", "C2"])

    def test_repairs_range_with_missing_end_column(self):
        self.assertEqual(cell_refs("BD2:4"), ["BD2", "BD3", "BD4"])

    def test_evaluates_malformed_whole_column_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            golden_path = Path(directory) / "golden.xlsx"
            output_path = Path(directory) / "output.xlsx"
            workbook = openpyxl.Workbook()
            workbook.active.title = "Sheet3"
            workbook["Sheet3"]["A1"] = "removed"
            workbook.create_sheet("Sheet4")["A1"] = "added"
            workbook.save(golden_path)
            workbook.save(output_path)

            result = evaluate_workbook(output_path, golden_path, "Sheet3'!A:G,'Sheet4'!A:G")

            self.assertEqual(result["hardSuccess"], 1)
            self.assertEqual(result["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
