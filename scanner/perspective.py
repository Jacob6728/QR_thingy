
import cv2
import numpy as np


def rectify_qr(frame, corners, output_size=400):
    """Transform a detected QR region into a square image."""

    source = np.asarray(
        corners,
        dtype=np.float32
    ).reshape(4, 2)

    if not np.isfinite(source).all():
        return None

    if not cv2.isContourConvex(source):
        return None

    if cv2.contourArea(source) < 100:
        return None

    destination = np.array([
        [0, 0],
        [output_size - 1, 0],
        [output_size - 1, output_size - 1],
        [0, output_size - 1]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(
        source,
        destination
    )

    warped = cv2.warpPerspective(
        frame,
        matrix,
        (output_size, output_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )

    return warped


def prepare_rectified_qr(warped, border_size=40):
    """Prepare a straightened QR image for decoding."""

    gray = cv2.cvtColor(
        warped,
        cv2.COLOR_BGR2GRAY
    )

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    padded = cv2.copyMakeBorder(
        binary,
        border_size,
        border_size,
        border_size,
        border_size,
        cv2.BORDER_CONSTANT,
        value=255
    )

    return padded
