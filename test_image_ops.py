"""Tests for image_ops."""
import numpy as np
import pytest

from image_ops import adjust_brightness, bgr_to_rgb, crop, flip_horizontal, top_half


@pytest.fixture
def image() -> np.ndarray:
    """A small 4x6 colour image with known values."""
    return np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)


def test_top_half_keeps_all_columns(image: np.ndarray) -> None:
    assert top_half(image).shape == (2, 6, 3)


def test_crop_rejects_box_outside_image(image: np.ndarray) -> None:
    with pytest.raises(ValueError):
        crop(image, 0, 10, 0, 6)


def test_flip_moves_first_column_to_last(image: np.ndarray) -> None:
    flipped = flip_horizontal(image)
    assert np.array_equal(flipped[:, -1], image[:, 0])


def test_brightness_clips_instead_of_wrapping() -> None:
    bright = np.full((2, 2, 3), 240, dtype=np.uint8)
    assert adjust_brightness(bright, 30).max() == 255


def test_bgr_to_rgb_swaps_first_and_last_channel(image: np.ndarray) -> None:
    rgb = bgr_to_rgb(image)
    assert np.array_equal(rgb[..., 0], image[..., 2])

def test_flip_twice_returns_original(image: np.ndarray) -> None:
    flipped_twice = flip_horizontal(flip_horizontal(image))
    assert np.array_equal(flipped_twice, image)
