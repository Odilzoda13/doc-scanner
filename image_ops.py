"""Basic image operations built on NumPy array maths."""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def crop(image: np.ndarray, top: int, bottom: int, left: int, right: int) -> np.ndarray:
    """Keep rows top:bottom and columns left:right."""
    height, width = image.shape[:2]
    if not (0 <= top < bottom <= height and 0 <= left < right <= width):
        raise ValueError(
            f"Crop box ({top}, {bottom}, {left}, {right}) is outside image {width}x{height}"
        )
    cropped = image[top:bottom, left:right]
    logger.debug("Cropped %s -> %s", image.shape, cropped.shape)
    return cropped


def top_half(image: np.ndarray) -> np.ndarray:
    """Return the top half of the image (all columns)."""
    height, width = image.shape[:2]
    return crop(image, 0, height // 2, 0, width)


def flip_horizontal(image: np.ndarray) -> np.ndarray:
    """Mirror the image left to right by reversing the columns."""
    return image[:, ::-1]


def adjust_brightness(image: np.ndarray, delta: int) -> np.ndarray:
    """Add delta to every pixel, clipping to 0..255 to avoid wrap-around."""
    widened = image.astype(np.int16) + delta
    result = np.clip(widened, 0, 255).astype(np.uint8)
    logger.info("Brightness %+d: mean %.1f -> %.1f", delta, image.mean(), result.mean())
    return result


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Swap OpenCV's BGR channel order to the RGB order other tools expect."""
    return image[:, :, ::-1]


