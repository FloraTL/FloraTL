from __future__ import annotations

from io import BytesIO

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from app.models.schemas import OCRPreprocessOptions


def load_and_validate_image(data: bytes, max_pixels: int) -> Image.Image:
    image = Image.open(BytesIO(data))
    if image.format not in {"PNG", "JPEG", "WEBP"}:
        raise ValueError("PNG, JPEG 또는 WebP 이미지만 지원합니다.")
    if image.width * image.height > max_pixels:
        raise ValueError("이미지 해상도가 제한을 초과합니다.")
    image.load()
    return image.convert("RGB")


def preprocess_image(image: Image.Image, options: OCRPreprocessOptions) -> tuple[Image.Image, float]:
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
    if options.contrast != 1:
        result = ImageEnhance.Contrast(result).enhance(options.contrast)
    if options.denoise:
        result = result.filter(ImageFilter.MedianFilter(3))
    if options.grayscale:
        result = ImageOps.grayscale(result).convert("RGB")
    if options.manga_mode:
        gray = ImageOps.grayscale(result)
        gray = ImageOps.autocontrast(gray, cutoff=1)
        gray = gray.filter(ImageFilter.UnsharpMask(radius=1.2, percent=145, threshold=3))
        result = gray.convert("RGB")
    return result, actual_scale
