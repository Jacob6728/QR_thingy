
import numpy as np

from scanner.perspective import (
    rectify_qr,
    prepare_rectified_qr
)

from scanner.qr_detector import detect_qr_codes


def test_rectified_output_size(qr_image):

    detections, _ = detect_qr_codes(qr_image)

    assert detections

    warped = rectify_qr(
        qr_image,
        detections[0]["corners"],
        output_size=400
    )

    assert warped is not None

    assert warped.shape[:2] == (400, 400)


def test_custom_output_size(qr_image):

    detections, _ = detect_qr_codes(qr_image)

    assert detections

    warped = rectify_qr(
        qr_image,
        detections[0]["corners"],
        output_size=200
    )

    assert warped is not None

    assert warped.shape[:2] == (200, 200)


def test_invalid_corners(qr_image):

    corners = np.array([
        [0, 0],
        [0, 0],
        [0, 0],
        [0, 0]
    ], dtype=np.float32)

    assert rectify_qr(
        qr_image,
        corners
    ) is None


def test_nonfinite_corners(qr_image):

    corners = np.array([
        [0, 0],
        [100, 0],
        [100, 100],
        [np.nan, 100]
    ], dtype=np.float32)

    assert rectify_qr(
        qr_image,
        corners
    ) is None


def test_prepared_image_is_binary(qr_image):

    prepared = prepare_rectified_qr(qr_image)

    assert prepared.ndim == 2

    assert set(
        np.unique(prepared)
    ).issubset({0, 255})


def test_quiet_zone_dimensions(qr_image):

    prepared = prepare_rectified_qr(
        qr_image,
        border_size=40
    )

    h, w = qr_image.shape[:2]

    assert prepared.shape == (
        h + 80,
        w + 80
    )


def test_quiet_zone_is_white(qr_image):

    prepared = prepare_rectified_qr(
        qr_image,
        border_size=40
    )

    assert np.all(prepared[:40, :] == 255)
    assert np.all(prepared[-40:, :] == 255)
    assert np.all(prepared[:, :40] == 255)
    assert np.all(prepared[:, -40:] == 255)
