"""Exercise upload boundaries with generated fixtures only."""

import unittest
from io import BytesIO
from unittest.mock import patch

from PIL import Image

from image_input import MAX_MB, ImageInputError, decode_image


def sample(fmt="PNG", mode="RGB", **kwargs):
    buffer = BytesIO()
    Image.new(mode, (8, 6)).save(buffer, format=fmt, **kwargs)
    return buffer.getvalue()


class TestImageInput(unittest.TestCase):
    def test_static_images_are_detached_rgb(self):
        for fmt, mode in (("PNG", "RGBA"), ("JPEG", "L"), ("JPEG", "RGB")):
            with self.subTest(fmt=fmt, mode=mode):
                image = decode_image(sample(fmt, mode))
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.size, (8, 6))
                self.assertEqual(image.getpixel((0, 0)), (0, 0, 0))
                self.assertEqual(image.info, {})

    def test_empty_invalid_or_disguised_upload(self):
        for data in (b"", b"invalid", sample("GIF"), sample("BMP")):
            with self.subTest(header=data[:6]), self.assertRaises(ImageInputError):
                decode_image(data)

    def test_camera_orientation_is_applied_before_metadata_removal(self):
        exif = Image.Exif()
        exif[274] = 6
        for fmt in ("JPEG", "PNG"):
            with self.subTest(fmt=fmt):
                image = decode_image(sample(fmt, exif=exif))
                self.assertEqual(image.size, (6, 8))
                self.assertFalse(image.info)

    def test_truncated_images(self):
        for fmt in ("PNG", "JPEG"):
            with self.subTest(fmt=fmt), self.assertRaises(ImageInputError):
                decode_image(sample(fmt)[:-16])

    def test_animation(self):
        data = sample(save_all=True, append_images=[Image.new("RGB", (8, 6), "red")])
        with self.assertRaisesRegex(ImageInputError, "frame"):
            decode_image(data)

    def test_byte_limit_before_parsing(self):
        with self.assertRaisesRegex(ImageInputError, "MB"):
            decode_image(bytes(MAX_MB * 1024**2 + 1))

    def test_pixel_limit(self):
        data = sample()
        with patch("image_input.MAX_PIXELS", 48):
            self.assertEqual(decode_image(data).size, (8, 6))
        with patch("image_input.MAX_PIXELS", 47), self.assertRaisesRegex(
            ImageInputError, "pixels"
        ):
            decode_image(data)

    def test_pillow_bomb_check(self):
        with patch.object(Image, "MAX_IMAGE_PIXELS", 10), self.assertRaisesRegex(
            ImageInputError, "pixels"
        ):
            decode_image(sample())
