"""Validate a single cell crop before allocating its RGB pixel buffer."""

from io import BytesIO
from struct import error as StructError

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_MB = 10
MAX_PIXELS = 16_000_000


class ImageInputError(ValueError):
    """A user-facing upload error safe to display in Streamlit."""


def decode_image(data: bytes) -> Image.Image:
    """Decode by file content and preserve the classifier's original RGB conversion."""
    if not data:
        raise ImageInputError("The file is empty. Select a PNG or JPEG image.")
    if len(data) > MAX_MB * 1024**2:
        raise ImageInputError(f"Choose a file no larger than {MAX_MB} MB.")

    try:
        with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as source:
            if source.width * source.height > MAX_PIXELS:
                raise Image.DecompressionBombError()
            if getattr(source, "is_animated", False):
                raise ImageInputError("Export one frame as a static PNG or JPEG.")
            source.verify()

        # Pillow requires reopening after verify(). Decode fully to catch
        # truncated pixel data that passed the container checks.
        with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as source:
            # Match camera orientation in both the preview and inference input.
            oriented = ImageOps.exif_transpose(source)
            rgb = oriented.convert("RGB")
            rgb.info.clear()
            return rgb
    except ImageInputError:
        raise
    except Image.DecompressionBombError:
        raise ImageInputError(
            f"Crop the image to at most {MAX_PIXELS:,} pixels and try again."
        ) from None
    except UnidentifiedImageError:
        raise ImageInputError("Choose a valid PNG or JPEG image.") from None
    except (OSError, ValueError, SyntaxError, EOFError, OverflowError, StructError):
        raise ImageInputError(
            "The image appears damaged. Re-export it as PNG or JPEG and try again."
        ) from None
