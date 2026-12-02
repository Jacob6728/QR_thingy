
import cv2
import numpy as np

from scanner.qr_detector import detect_qr_codes


def test_detect_clean_qr(qr_image):

    detections, candidates = detect_qr_codes(
        qr_image
    )

    assert len(detections) >= 1


def test_finder_patterns_detected(qr_image):

    detections, candidates = detect_qr_codes(
        qr_image
    )

    assert len(candidates) >= 3


def test_detection_has_four_corners(qr_image):

    detections, _ = detect_qr_codes(qr_image)

    assert detections

    corners = np.asarray(
        detections[0]["corners"]
    )

    assert corners.shape == (4, 2)


def test_detection_corners_are_finite(qr_image):

    detections, _ = detect_qr_codes(qr_image)

    assert detections

    corners = np.asarray(
        detections[0]["corners"]
    )

    assert np.isfinite(corners).all()


def test_detection_polygon_is_convex(qr_image):

    detections, _ = detect_qr_codes(qr_image)

    assert detections

    corners = np.asarray(
        detections[0]["corners"],
        dtype=np.float32
    )

    assert cv2.isContourConvex(corners)


def test_detection_polygon_has_area(qr_image):

    detections, _ = detect_qr_codes(qr_image)

    assert detections

    corners = np.asarray(
        detections[0]["corners"],
        dtype=np.float32
    )

    assert cv2.contourArea(corners) > 100


def test_detection_metadata(qr_image):

    detections, _ = detect_qr_codes(qr_image)

    assert detections

    required_keys = {
        "corners",
        "finder_patterns",
        "score",
        "method",
        "scale"
    }

    assert required_keys.issubset(
        detections[0].keys()
    )


def test_blank_image_not_detected(blank_image):

    detections, _ = detect_qr_codes(
        blank_image
    )

    assert len(detections) == 0


def test_rotated_qr(qr_image):

    rotated = cv2.rotate(
        qr_image,
        cv2.ROTATE_90_CLOCKWISE
    )

    detections, _ = detect_qr_codes(rotated)

    assert len(detections) >= 1


def test_detection_does_not_modify_input(qr_image):

    original = qr_image.copy()

    detect_qr_codes(qr_image)

    assert np.array_equal(
        qr_image,
        original
    )
