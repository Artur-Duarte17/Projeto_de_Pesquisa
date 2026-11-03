from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from retrieval.adapters.album_store import Album, album_read_failures, album_summary


class AlbumSummaryTests(unittest.TestCase):
    def test_multiface_images_and_unreadable_files_are_not_counted_as_photos_with_faces(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            album = Album("Teste", root, root / "photos", True)
            album.face_index.mkdir()
            album.global_index.mkdir()
            (album.face_index / "face_index_manifest.json").write_text(json.dumps({"extra": {
                "images_scanned": 30, "face_embeddings": 29, "images_without_face": 1, "read_failures": 1}}), encoding="utf-8")
            (album.global_index / "global_index_manifest.json").write_text(json.dumps({"extra": {
                "images_scanned": 30, "embeddings": 29, "failures": 1}}), encoding="utf-8")
            summary = album_summary(album)
            self.assertEqual(summary["images_scanned"], 30)
            self.assertEqual(summary["images_indexed"], 29)
            self.assertEqual(summary["images_with_faces"], 28)
            self.assertEqual(summary["images_without_faces"], 1)
            self.assertEqual(summary["face_read_failures"], 1)
            self.assertEqual(summary["global_failures"], 1)

    def test_historical_album_without_counts_does_not_invent_zero_photos(self):
        with tempfile.TemporaryDirectory() as temporary:
            album = Album("Histórico", Path(temporary), None, True)
            summary = album_summary(album)
            for field in ("images_scanned", "images_indexed", "images_with_faces", "images_without_faces"):
                self.assertIsNone(summary[field])
            self.assertEqual(album_read_failures(album), [])

    def test_failure_list_preserves_unicode_and_bounds_large_reports(self):
        with tempfile.TemporaryDirectory() as temporary:
            album = Album("Teste", Path(temporary), None, True)
            album.global_index.mkdir()
            with (album.global_index / "global_failures.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["image_path", "error"])
                writer.writeheader()
                writer.writerows([{"image_path": r"C:\Fotos\Álbum\foto inválida.jpg", "error": "decoder"},
                                 {"image_path": r"C:\Fotos\outra.png", "error": "other decoder"}])
            self.assertEqual(album_read_failures(album, limit=1), [{"filename": "foto inválida.jpg", "diagnostic": "decoder"}])

    def test_corrupt_upload_has_actionable_message_with_separate_diagnostic(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            query = folder / "private_path_invalid.jpg"
            query.write_bytes(b"not an image")
            album = Album("Teste", folder / "indexes", folder, True)
            upload = mock.Mock()
            upload.name = "invalid.jpg"
            with mock.patch("retrieval.adapters.album_store.discover_albums", return_value=[album]), mock.patch(
                "streamlit.file_uploader", return_value=upload
            ), mock.patch("app.runtime.save_upload", return_value=query):
                app = AppTest.from_file(str(ROOT / "scripts/app/streamlit_app.py")).run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.error), 1)
            self.assertIn("Verifique se o arquivo abre normalmente", app.error[0].value)
            self.assertNotIn(str(query), app.error[0].value)
            self.assertNotIn("cannot identify", app.error[0].value)
            self.assertTrue(any(item.label == "Detalhes técnicos do erro" for item in app.expander))
            self.assertTrue(any(query.name in item.value and "UnidentifiedImageError" in item.value for item in app.code))


if __name__ == "__main__":
    unittest.main()
