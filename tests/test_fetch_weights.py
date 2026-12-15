import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import fetch_weights


class FetchWeightsTest(unittest.TestCase):
    def test_allowlist_and_repeat_offline(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "encoder").write_bytes(b"model")
            (root / "private").write_bytes(b"ignore")
            spec = dict(repo="example", revision="1"*40, sha256={"encoder": hashlib.sha256(b"model").hexdigest()})
            with patch.object(fetch_weights.merge_t3m, "snapshot", return_value=root) as download:
                fetch_weights.install_asr(root, "installed", spec)
                fetch_weights.install_asr(root, "installed", spec)
                download.assert_called_once()
            self.assertFalse((root / "installed/private").exists())
            (root / "installed/encoder").write_bytes(b"other")
            with self.assertRaises(ValueError):
                fetch_weights.install_asr(root, "installed", spec)
            self.assertEqual((root / "installed/encoder").read_bytes(), b"other")

    def test_invalid_download_never_installed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "encoder").write_bytes(b"invalid")
            spec = dict(repo="example", revision="1"*40, sha256={"encoder": "0"*64})
            with patch.object(fetch_weights.merge_t3m, "snapshot", return_value=root):
                with self.assertRaises(ValueError):
                    fetch_weights.install_asr(root, "installed", spec)
            self.assertFalse((root / "installed").exists())
