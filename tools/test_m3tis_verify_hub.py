import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import m3tis_verify_hub


class BundleVerification(unittest.TestCase):
    def test_local_and_published_download_manifests_are_excluded(self):
        tree = [
            {"path": "config.json", "size": 2, "blob_id": "9e26dfeeb6e641a33dae4961196235bdb965b21b"},
            {"path": ".m3tis-download.json", "size": 70},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "config.json").write_bytes(b"{}")
            (directory / ".m3tis-download.json").write_text("local state")
            with patch.object(m3tis_verify_hub, "hf_json", side_effect=[{"sha": "pinned", "private": False}, tree]):
                report = m3tis_verify_hub.verify("test/repo", directory)
        self.assertTrue(report["match"])
        self.assertEqual(report["total_bytes"], 2)
        self.assertEqual(list(report["files"]), ["config.json"])


if __name__ == "__main__":
    unittest.main()
