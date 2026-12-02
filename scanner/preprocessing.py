
import cv2


def to_grayscale(frame):
    """Convert a BGR image to grayscale."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def gaussian_blur(gray):
    """Reduce image noise."""
    return cv2.GaussianBlur(gray, (5, 5), 0)


def adaptive_threshold(gray, block_size=11, constant=2):
    """Apply adaptive Gaussian thresholding."""
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        constant
    )


def otsu_threshold(gray):
    """Apply automatic global thresholding."""
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return binary


def process_frame(frame):
    """Return preprocessing stages for the GUI."""

    gray = to_grayscale(frame)
    blurred = gaussian_blur(gray)

    return {
        "Original": frame,
        "Grayscale": gray,
        "Gaussian Blur": blurred,
        "Threshold": adaptive_threshold(blurred),
        "Otsu Threshold": otsu_threshold(blurred)
    }


def detection_thresholds(frame):
    """Generate alternative binary images for detection."""

    gray = to_grayscale(frame)
    blurred = gaussian_blur(gray)

    yield "Otsu", cv2.bitwise_not(
        otsu_threshold(blurred)
    )

    for block_size in (11, 31, 61):

        binary = adaptive_threshold(
            blurred,
            block_size=block_size,
            constant=3
        )

        yield f"Adaptive {block_size}", cv2.bitwise_not(binary)
