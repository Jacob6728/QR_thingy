
import numpy as np

from scanner.preprocessing import (
    to_grayscale,
    gaussian_blur,
    adaptive_threshold,
    otsu_threshold,
    process_frame
)


def test_grayscale_dimensions(sample_image):

    gray = to_grayscale(sample_image)

    assert gray.ndim == 2

    assert gray.shape == sample_image.shape[:2]


def test_grayscale_dtype(sample_image):

    gray = to_grayscale(sample_image)

    assert gray.dtype == np.uint8


def test_gaussian_blur_dimensions(sample_image):

    gray = to_grayscale(sample_image)

    blurred = gaussian_blur(gray)

    assert blurred.shape == gray.shape


def test_gaussian_blur_changes_image(sample_image):

    gray = to_grayscale(sample_image)

    blurred = gaussian_blur(gray)

    assert not np.array_equal(gray, blurred)


def test_adaptive_threshold_binary(sample_image):

    gray = to_grayscale(sample_image)

    binary = adaptive_threshold(gray)

    values = set(np.unique(binary))

    assert values.issubset({0, 255})


def test_otsu_threshold_binary(sample_image):

    gray = to_grayscale(sample_image)

    binary = otsu_threshold(gray)

    values = set(np.unique(binary))

    assert values.issubset({0, 255})


def test_process_frame_stages(sample_image):

    stages = process_frame(sample_image)

    expected = {
        "Original",
        "Grayscale",
        "Gaussian Blur",
        "Threshold",
        "Otsu Threshold"
    }

    assert expected.issubset(stages.keys())


def test_process_frame_original_unchanged(sample_image):

    original = sample_image.copy()

    process_frame(sample_image)

    assert np.array_equal(
        sample_image,
        original
    )
