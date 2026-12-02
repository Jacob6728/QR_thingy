
import cv2
import numpy as np
import pytest


@pytest.fixture
def sample_text():
    return "Hello World"


@pytest.fixture
def qr_image(sample_text):

    encoder = cv2.QRCodeEncoder_create()

    qr = encoder.encode(sample_text)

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

    return cv2.cvtColor(
        qr,
        cv2.COLOR_GRAY2BGR
    )


@pytest.fixture
def blank_image():

    return np.full(
        (500, 500, 3),
        255,
        dtype=np.uint8
    )


@pytest.fixture
def sample_image():

    image = np.full(
        (300, 400, 3),
        255,
        dtype=np.uint8
    )

    cv2.rectangle(
        image,
        (100, 75),
        (300, 225),
        (0, 0, 0),
        -1
    )

    return image
