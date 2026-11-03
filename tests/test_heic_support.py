from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from retrieval.adapters.files import list_images
from retrieval.adapters.image_io import is_heif, open_image, oriented_rgb, read_image_bgr
from retrieval.adapters.image_preview import load_gallery_preview


class HeicSupportTests(unittest.TestCase):
    def test_heic_files_are_discovered_in_nested_folders(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            nested = folder / "trip"
            nested.mkdir()
            heic = folder / "family.HEIC"
            heif = nested / "portrait.heif"
            movie = nested / "clip.mov"
            for path in (heic, heif, movie):
                path.touch()
            self.assertEqual(set(list_images(folder)), {heic, heif})

    def test_heic_face_decoder_converts_rgb_to_bgr(self):
        image = Image.new("RGB", (4, 3), color=(10, 20, 30))
        path = Path("family.HEIC")
        with mock.patch("retrieval.adapters.image_io._register_heif_opener") as register, mock.patch(
            "retrieval.adapters.image_io.Image.open", return_value=image
        ):
            decoded = read_image_bgr(path)
        self.assertTrue(is_heif(path))
        register.assert_called_once_with()
        self.assertEqual(decoded.shape, (3, 4, 3))
        self.assertEqual(decoded[0, 0].tolist(), [30, 20, 10])

    def test_heic_preview_is_bounded_without_changing_original(self):
        image = Image.new("RGB", (1600, 800), color=(10, 20, 30))
        with mock.patch("retrieval.adapters.image_io._register_heif_opener"), mock.patch(
            "retrieval.adapters.image_io.Image.open", return_value=image
        ):
            preview = load_gallery_preview(Path("family.heic"), max_side=400)
        self.assertEqual(preview.shape, (200, 400, 3))
        self.assertEqual(preview[0, 0].tolist(), [10, 20, 30])

    def test_jpeg_preserves_opencv_pixels_and_exif_orientation(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "ordinary.jpg"
            image = Image.new("RGB", (8, 4), color=(10, 20, 30))
            image.getexif()[274] = 6
            image.save(path, exif=image.getexif())
            expected = cv2.imread(str(path))
            self.assertIsNotNone(expected)
            np.testing.assert_array_equal(read_image_bgr(path), expected)

    def test_real_images_in_unicode_folders_are_decoded_without_renaming(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "Cerco de Jericó" / "1º dia" / "家庭"
            folder.mkdir(parents=True)
            for extension in ("JPG", "png", "bmp", "webp"):
                with self.subTest(extension=extension):
                    path = folder / f"fotografia çã.{extension}"
                    Image.new("RGB", (16, 12), color=(40, 80, 120)).save(path)
                    original = path.read_bytes()
                    decoded = read_image_bgr(path)
                    self.assertIsNotNone(decoded)
                    self.assertEqual(decoded.shape, (12, 16, 3))
                    self.assertTrue(np.allclose(decoded[0, 0], [120, 80, 40], atol=3))
                    self.assertEqual(path.read_bytes(), original)

    def test_missing_empty_and_corrupt_images_return_none(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            empty = folder / "empty.jpg"
            empty.touch()
            corrupt = folder / "corrupt.jpg"
            corrupt.write_bytes(b"not an image")
            for path in (empty, corrupt, folder / "missing.jpg"):
                with self.subTest(path=path):
                    self.assertIsNone(read_image_bgr(path))

    def test_open_heic_requests_plugin_registration(self):
        image = Image.new("RGB", (4, 3))
        with mock.patch("retrieval.adapters.image_io._register_heif_opener") as register, mock.patch(
            "retrieval.adapters.image_io.Image.open", return_value=image
        ) as opened:
            self.assertIs(open_image(Path("family.heif")), image)
        register.assert_called_once_with()
        opened.assert_called_once_with(Path("family.heif"))

    def test_heic_orientation_is_applied_without_changing_jpeg_policy(self):
        image = Image.new("RGB", (8, 4))
        image.getexif()[274] = 6
        self.assertEqual(oriented_rgb(image, Path("portrait.heic")).size, (4, 8))
        self.assertEqual(oriented_rgb(image, Path("portrait.jpg")).size, (8, 4))

    def test_real_heic_codec_reads_face_global_and_preview(self):
        # Synthetic temporary photograph: no private album or mock decoder.
        try:
            from pillow_heif import register_heif_opener
        except ImportError:
            self.fail("Instale pillow-heif==1.8.0 no ambiente antes de executar este teste")
        register_heif_opener(thumbnails=False)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "synthetic.heic"
            image = Image.new("RGB", (64, 48), color=(40, 80, 120))
            image.save(path, format="HEIF", quality=90)
            decoded_bgr = read_image_bgr(path)
            self.assertIsNotNone(decoded_bgr)
            self.assertEqual(decoded_bgr.shape, (48, 64, 3))
            with open_image(path) as source:
                global_rgb = np.asarray(oriented_rgb(source, path))
            np.testing.assert_array_equal(decoded_bgr[:, :, ::-1], global_rgb)
            self.assertEqual(load_gallery_preview(path, max_side=32).shape, (24, 32, 3))
