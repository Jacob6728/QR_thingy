
import cv2
import numpy as np

from scanner.perspective import (
    rectify_qr,
    prepare_rectified_qr
)


class QRDecoder:
    """Decode QR codes localized by the custom detector."""

    def __init__(self):
        self.decoder = cv2.QRCodeDetector()

    def decode_image(self, image):
        """Decode an already localized QR image."""

        height, width = image.shape[:2]

        points = np.array([
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1]
        ], dtype=np.float32).reshape(1, 4, 2)

        try:
            text, _ = self.decoder.decode(
                image,
                points
            )

        except (cv2.error, UnicodeDecodeError):
            return None

        return text if text else None

    def decode_detection(self, frame, detection):
        """Decode one custom QR detection."""

        corners = detection["corners"]

        # First attempt: decode directly using
        # the corners found by our custom detector.
        points = np.asarray(
            corners,
            dtype=np.float32
        ).reshape(1, 4, 2)

        try:
            text, _ = self.decoder.decode(
                frame,
                points
            )

            if text:
                return {
                    "text": text,
                    "method": "Direct decoding"
                }

        except (cv2.error, UnicodeDecodeError):
            pass

        # Second attempt: perspective correction.
        warped = rectify_qr(frame, corners)

        if warped is None:
            return None

        text = self.decode_image(warped)

        if text:
            return {
                "text": text,
                "method": "Perspective corrected"
            }

        # Third attempt: grayscale image.
        gray = cv2.cvtColor(
            warped,
            cv2.COLOR_BGR2GRAY
        )

        text = self.decode_image(gray)

        if text:
            return {
                "text": text,
                "method": "Grayscale"
            }

        # Fourth attempt: binary thresholding.
        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        text = self.decode_image(binary)

        if text:
            return {
                "text": text,
                "method": "Binary threshold"
            }

        # Final attempt: localized image with
        # an additional white quiet zone.
        prepared = prepare_rectified_qr(warped)

        border = (prepared.shape[0] - warped.shape[0]) // 2
        height, width = warped.shape[:2]

        padded_points = np.array([
            [border, border],
            [border + width - 1, border],
            [border + width - 1, border + height - 1],
            [border, border + height - 1]
        ], dtype=np.float32).reshape(1, 4, 2)

        try:
            text, _ = self.decoder.decode(
                prepared,
                padded_points
            )

            if text:
                return {
                    "text": text,
                    "method": "Binary with quiet zone"
                }

        except (cv2.error, UnicodeDecodeError):
            pass

        return None

    def decode_detections(self, frame, detections):
        """Decode all fresh QR detections."""

        results = []

        for detection in detections:

            if detection.get("stale", False):
                continue

            result = self.decode_detection(
                frame,
                detection
            )

            if result is not None:

                result["corners"] = detection["corners"]
                results.append(result)

        return results
