import json
import os
import tempfile
import unittest
from pathlib import Path

from backend.app.runtime import ArtifactStore, RuntimeArtifactError


class ArtifactStoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = ArtifactStore(self.tmp.name, max_bytes=32)

    def tearDown(self):
        self.tmp.cleanup()

    def test_put_get_and_read_bytes_are_content_addressed_and_redacted(self):
        meta = self.store.put_bytes(b"hello", kind="text", filename="note.txt", metadata={"api_key": "secret", "label": "ok"})
        self.assertEqual(meta["size"], 5)
        self.assertEqual(meta["metadata"]["api_key"], "[REDACTED]")
        self.assertTrue(meta["relative_path"].startswith("content/"))
        self.assertEqual(self.store.read_bytes(meta["artifact_id"]), b"hello")

        again = self.store.put_bytes(b"hello", kind="text", filename="note.txt", metadata={"label": "ignored"})
        self.assertEqual(again["artifact_id"], meta["artifact_id"])
        self.assertEqual(self.store.get(meta["artifact_id"])["content_hash"], meta["content_hash"])

    def test_rejects_oversize_and_unsafe_filename(self):
        with self.assertRaises(RuntimeArtifactError) as large:
            self.store.put_bytes(b"x" * 33, kind="text")
        self.assertEqual(large.exception.code, "ARTIFACT_TOO_LARGE")
        self.assertEqual(large.exception.status_code, 413)

        for filename in ("../evil.txt", "/tmp/evil.txt", "nested/file.txt"):
            with self.assertRaises(RuntimeArtifactError):
                self.store.put_bytes(b"ok", kind="text", filename=filename)

    def test_read_rejects_tampered_metadata_path_escape(self):
        meta = self.store.put_bytes(b"safe", kind="binary")
        meta_path = Path(self.tmp.name) / "metadata" / f"{meta['artifact_id']}.json"
        record = json.loads(meta_path.read_text(encoding="utf-8"))
        record["relative_path"] = "../outside.bin"
        meta_path.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaises(RuntimeArtifactError) as ctx:
            self.store.get(meta["artifact_id"])
        self.assertEqual(ctx.exception.code, "ARTIFACT_PATH_ESCAPE")

    @unittest.skipIf(not hasattr(os, "symlink"), "平台不支持 symlink")
    def test_read_rejects_symlink_content(self):
        meta = self.store.put_bytes(b"safe", kind="binary")
        content_path = Path(self.tmp.name) / meta["relative_path"]
        content_path.unlink()
        os.symlink(Path(self.tmp.name) / "missing-target", content_path)
        with self.assertRaises(RuntimeArtifactError) as ctx:
            self.store.read_bytes(meta["artifact_id"])
        self.assertIn(ctx.exception.code, {"ARTIFACT_SYMLINK", "ARTIFACT_NOT_FOUND", "ARTIFACT_PATH_ESCAPE"})

    def test_unknown_artifact_is_404_and_secret_never_serializes(self):
        with self.assertRaises(RuntimeArtifactError) as ctx:
            self.store.get("art_00000000000000000000000000000000")
        self.assertEqual(ctx.exception.status_code, 404)
        meta = self.store.put_bytes(b"{}", kind="json", metadata={"password": "p"})
        raw_meta = (Path(self.tmp.name) / "metadata" / f"{meta['artifact_id']}.json").read_text(encoding="utf-8")
        self.assertNotIn('"password":"p"', raw_meta)
        self.assertIn("[REDACTED]", raw_meta)


if __name__ == "__main__":
    unittest.main()
