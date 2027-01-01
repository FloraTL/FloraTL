from __future__ import annotations

from io import BytesIO

from PIL import Image, ImageFilter, ImageOps, ImageStat

from app.models.schemas import OCRPreprocessOptions


def load_and_validate_image(data: bytes, max_pixels: int) -> Image.Image:
    image = Image.open(BytesIO(data))
    if image.format not in {"PNG", "JPEG", "WEBP"}:
        raise ValueError("Only PNG, JPEG and WebP")
    if image.width * image.height > max_pixels:
        raise ValueError(say("api.tooManyPixels"))
    image.load()
    return image.convert("RGB")


def with_contrast(image: Image.Image, factor: float) -> Image.Image:
    """The same as ``ImageEnhance.Contrast``, but with a table of the 256 values, in half the time."""
    mean = int(ImageStat.Stat(image.convert("L")).mean[0] + 0.5)
    values = Image.frombytes("L", (256, 1), bytes(range(256)))
    table = Image.blend(Image.new("L", values.size, mean), values, factor).tobytes()
    return image.point(list(table) * len(image.getbands()))


def scaled_image(image: Image.Image, options: OCRPreprocessOptions) -> tuple[Image.Image, float]:
    result = image
    # Keep the OCR tensor bounded even for 4K/8K captures. Coordinates are
    # mapped back with the actual scale, so overlays still align correctly.
    actual_scale = min(
        options.scale,
        2048 / max(1, image.width, image.height),
        (6_000_000 / max(1, image.width * image.height)) ** 0.5,
    )
    if abs(actual_scale - 1) > 0.001:
        result = result.resize(
            (max(1, round(result.width * actual_scale)), max(1, round(result.height * actual_scale))),
            Image.Resampling.LANCZOS,
        )
    return result, actual_scale


def enhanced_image(image: Image.Image, options: OCRPreprocessOptions) -> Image.Image:
    result = image
    if options.contrast != 1:
        result = with_contrast(result, options.contrast)
    if options.denoise:
        result = result.filter(ImageFilter.MedianFilter(3))
    if options.grayscale:
        result = ImageOps.grayscale(result).convert("RGB")
    if options.manga_mode:
        gray = ImageOps.grayscale(result)
        gray = ImageOps.autocontrast(gray, cutoff=1)
        gray = gray.filter(ImageFilter.UnsharpMask(radius=1.2, percent=145, threshold=3))
        result = gray.convert("RGB")
    return result


def preprocess_image(image: Image.Image, options: OCRPreprocessOptions) -> tuple[Image.Image, float]:
    scaled, actual_scale = scaled_image(image, options)
    return enhanced_image(scaled, options), actual_scale
