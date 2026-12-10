from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

from inspect_image import load_image

logger = logging.getLogger(__name__)


def detect_edges(image: np.ndarray, low: int = 75, high: int = 200) -> np.ndarray:
    """Return a black-and-white edge map of the image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, low, high)
    logger.info("Edge pixels: %d of %d", int(np.count_nonzero(edges)), edges.size)
    return edges


def find_page_corners(edges: np.ndarray) -> np.ndarray | None:
    """Return the 4 corners of the largest four-sided contour, or None."""
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    logger.info("Found %d contours", len(contours))
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4:
            logger.info("Page found, area %.0f pixels", cv2.contourArea(approx))
            return approx.reshape(4, 2)
    logger.warning("No four-sided contour found")
    return None


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Find a document page in a photo.")
    parser.add_argument("image", type=Path, help="Path to a photo of a document")
    args = parser.parse_args()

    try:
        image = load_image(args.image)
    except (FileNotFoundError, ValueError) as err:
        logger.error("%s", err)
        return 1

    edges = detect_edges(image)
    corners = find_page_corners(edges)

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    cv2.imwrite(str(out_dir / "edges.jpg"), edges)
    if corners is None:
        return 2

    outlined = image.copy()
    cv2.drawContours(outlined, [corners], -1, (0, 255, 0), 5)
    cv2.imwrite(str(out_dir / "outlined.jpg"), outlined)
    logger.info("Corners: %s", corners.tolist())
    return 0


if __name__ == "__main__":
    sys.exit(main())