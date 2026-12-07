"""Load an image and report its basic properties."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def load_image(path: Path) -> np.ndarray:
    """Read an image from disk as a BGR array."""
    if not path.exists():
        raise FileNotFoundError(f"No file at {path}")
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"OpenCV could not decode {path}")
    logger.info("Loaded %s with shape %s", path.name, image.shape)
    return image


def mean_brightness(image: np.ndarray) -> float:
    """Return average brightness from 0 (black) to 255 (white)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Inspect an image.")
    parser.add_argument("image", type=Path, help="Path to an image file")
    args = parser.parse_args()

    try:
        image = load_image(args.image)
    except (FileNotFoundError, ValueError) as err:
        logger.error("%s", err)
        return 1

    height, width, channels = image.shape
    brightness = mean_brightness(image)
    logger.info("Size: %d x %d pixels, %d channels", width, height, channels)
    logger.info("Mean brightness: %.1f / 255", brightness)
    if brightness < 60:
        logger.warning("Image is very dark; scanning may fail")
    return 0


if __name__ == "__main__":
    sys.exit(main())|