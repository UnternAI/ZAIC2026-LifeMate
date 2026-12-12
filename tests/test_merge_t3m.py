import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import merge_t3m


class MergeT3MTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.base = self.root / "local base"
        self.adapter = self.root / "local adapter"
        self.output = self.root / "text model"
        self.base.mkdir()
        self.adapter.mkdir()
        self.base_file = self.base / "tokenizer.json"
        self.base_file.write_bytes(b"pinned tokenizer")
        self.adapter_file = self.adapter / "adapter_model.safetensors"
        self.adapter_file.write_bytes(b"pinned adapter")
        patcher = patch.multiple(
            merge_t3m,
            BASE_SHA256={"tokenizer.json": hashlib.sha256(b"pinned tokenizer").hexdigest()},
            ADAPTER_SHA256={"adapter_model.safetensors": hashlib.sha256(b"pinned adapter").hexdigest()},
            MERGED_SHA256={"model.safetensors": hashlib.sha256(b"merged model").hexdigest()},
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_local_inputs_and_verified_output(self):
        (self.adapter / "tokenizer.json").write_bytes(b"unrelated local tokenizer")

        def run_merge(command, *, check):
            self.assertTrue(check)
            self.assertEqual(Path(command[1]).name, "merge_text_lora.py")
            locations = dict(zip(command[2::2], command[3::2]))
            self.assertEqual(Path(locations["--base"], "tokenizer.json").read_bytes(), b"pinned tokenizer")
            self.assertFalse(Path(locations["--adapter"], "tokenizer.json").exists())
            self.assertEqual(Path(locations["--adapter"], self.adapter_file.name).read_bytes(), b"pinned adapter")
            merged = Path(locations["--out"])
            merged.mkdir()
            (merged / "model.safetensors").write_bytes(b"merged model")

        with patch.object(merge_t3m, "snapshot") as snapshot, patch.object(subprocess, "run", side_effect=run_merge):
            self.assertEqual(merge_t3m.rebuild(self.base, self.adapter, self.output), self.output)
        snapshot.assert_not_called()
        self.assertEqual((self.output / "model.safetensors").read_bytes(), b"merged model")
        self.assertEqual(list(self.root.glob(".merge-t3m-*")), [])

    def test_corrupt_adapter_stops_before_base_download(self):
        self.adapter_file.write_bytes(b"corrupt adapter")
        with patch.object(merge_t3m, "snapshot") as snapshot, patch.object(subprocess, "run") as merge:
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                merge_t3m.rebuild(None, self.adapter, self.output)
        snapshot.assert_not_called()
        merge.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_bad_output_is_discarded(self):
        def run_merge(command, *, check):
            merged = Path(command[-1])
            merged.mkdir()
            (merged / "model.safetensors").write_bytes(b"invalid output")

        with patch.object(subprocess, "run", side_effect=run_merge):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                merge_t3m.rebuild(self.base, self.adapter, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob(".merge-t3m-*")), [])

    def test_existing_output_is_preserved(self):
        self.output.symlink_to(self.root / "missing")
        with patch.object(merge_t3m, "snapshot") as snapshot:
            with self.assertRaises(FileExistsError):
                merge_t3m.rebuild(None, None, self.output)
        snapshot.assert_not_called()
        self.assertTrue(self.output.is_symlink())

    def test_download_uses_pinned_revision_and_no_token(self):
        download = Mock(return_value=str(self.base))
        revision = "f" * 40
        with patch.dict("sys.modules", {"huggingface_hub": SimpleNamespace(snapshot_download=download)}):
            self.assertEqual(merge_t3m.snapshot("owner/repo", revision, {"config.json": ""}), self.base)
        download.assert_called_once_with(repo_id="owner/repo", revision=revision,
                                         allow_patterns=["config.json"], token=False)

    def test_default_download_verifies_adapter_first(self):
        self.adapter_file.write_bytes(b"wrong revision")
        with patch.object(merge_t3m, "snapshot", return_value=self.adapter) as download:
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                merge_t3m.rebuild(None, None, self.output)
        download.assert_called_once_with(merge_t3m.ADAPTER_REPO, merge_t3m.ADAPTER_REVISION,
                                         merge_t3m.ADAPTER_SHA256)
        self.assertRegex(merge_t3m.ADAPTER_REVISION, "^[0-9a-f]{40}$")
        self.assertFalse(self.output.exists())
