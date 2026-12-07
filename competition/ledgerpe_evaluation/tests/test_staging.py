import unittest
from pathlib import Path
from unittest.mock import patch

from competition.ledgerpe_evaluation.staging import stage_inputs


class StagingTests(unittest.TestCase):
    def test_final_staging_cannot_read_gold_without_selection_seal(self):
        with patch("competition.ledgerpe_evaluation.staging.read_record") as read:
            with self.assertRaisesRegex(ValueError, "before the development selection seal"):
                stage_inputs(Path("/private"), Path("/scratch/new"), "test")
            read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
