
import cv2
import pytest

from scanner.decoder import QRDecoder
from scanner.qr_detector import detect_qr_codes


def test_decode_plain_text(qr_image, sample_text):

    decoder = QRDecoder()

    detections, _ = detect_qr_codes(qr_image)

    assert detections

    results = decoder.decode_detections(
        qr_image,
        detections
    )

    assert any(
        result["text"] == sample_text
        for result in results
    )


@pytest.mark.parametrize("payload", [
    "https://example.com",
    "1234567890",
    "mailto:test@example.com",
    "WIFI:T:WPA;S:TestNetwork;P:TestPassword;;",
    "Custom QR Vision Scanner"
])
def test_decode_payload_types(payload):

    encoder = cv2.QRCodeEncoder_create()

    qr = encoder.encode(payload)

    qr = cv2.resize(
        qr,
        None,
        fx=16,
        fy=16,
        interpolation=cv2.INTER_NEAREST
    )

    qr = cv2.copyMakeBorder(
        qr,
        60, 60, 60, 60,
        cv2.BORDER_CONSTANT,
        value=255
    )

    frame = cv2.cvtColor(
        qr,
        cv2.COLOR_GRAY2BGR
    )

    detections, _ = detect_qr_codes(frame)

    decoder = QRDecoder()

    results = decoder.decode_detections(
        frame,
        detections
    )

    assert any(
        result["text"] == payload
        for result in results
    )


def test_decode_no_detections(blank_image):

    decoder = QRDecoder()

    results = decoder.decode_detections(
        blank_image,
        []
    )

    assert results == []


def test_skip_stale_detection(qr_image):

    detections, _ = detect_qr_codes(qr_image)

    assert detections

    stale = detections[0].copy()

    stale["stale"] = True

    decoder = QRDecoder()

    results = decoder.decode_detections(
        qr_image,
        [stale]
    )

    assert results == []


def test_decoding_metadata(qr_image):

    detections, _ = detect_qr_codes(qr_image)

    decoder = QRDecoder()

    results = decoder.decode_detections(
        qr_image,
        detections
    )

    assert results

    assert "text" in results[0]
    assert "method" in results[0]
    assert "corners" in results[0]


def test_decode_rotated_qr(qr_image, sample_text):

    rotated = cv2.rotate(
        qr_image,
        cv2.ROTATE_90_CLOCKWISE
    )

    detections, _ = detect_qr_codes(rotated)

    decoder = QRDecoder()

    results = decoder.decode_detections(
        rotated,
        detections
    )

    assert any(
        result["text"] == sample_text
        for result in results
    )
