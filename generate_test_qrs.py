
from pathlib import Path

import cv2
import numpy as np


OUTPUT_DIR = Path(__file__).resolve().parent / "captures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

encoder = cv2.QRCodeEncoder_create()
rng = np.random.default_rng(42)


def generate_qr(text, size=400):
    qr = encoder.encode(text)

    qr = cv2.resize(
        qr,
        (size, size),
        interpolation=cv2.INTER_NEAREST
    )

    return cv2.copyMakeBorder(
        qr, 60, 60, 60, 60,
        cv2.BORDER_CONSTANT,
        value=255
    )


def save(name, image):
    path = OUTPUT_DIR / f"test_{name}.png"

    if not cv2.imwrite(str(path), image):
        raise IOError(f"Failed to save {path}")

    print(f"Created: {path.name}")


def rotate(image, angle):
    h, w = image.shape[:2]

    matrix = cv2.getRotationMatrix2D(
        (w / 2, h / 2), angle, 1
    )

    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])

    new_w = int(w * cos + h * sin)
    new_h = int(h * cos + w * sin)

    matrix[0, 2] += new_w / 2 - w / 2
    matrix[1, 2] += new_h / 2 - h / 2

    return cv2.warpAffine(
        image,
        matrix,
        (new_w, new_h),
        borderValue=255
    )


def perspective(image, strength):
    h, w = image.shape[:2]

    source = np.float32([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ])

    destination = np.float32([
        [w * strength, h * strength],
        [w - 1, 0],
        [w * (1 - strength), h - 1],
        [0, h * (1 - strength)]
    ])

    matrix = cv2.getPerspectiveTransform(
        source, destination
    )

    return cv2.warpPerspective(
        image,
        matrix,
        (w, h),
        borderValue=255
    )


def add_noise(image, intensity):
    noise = rng.normal(
        0, intensity, image.shape
    )

    return np.clip(
        image.astype(np.float32) + noise,
        0, 255
    ).astype(np.uint8)


def adjust_brightness(image, factor):
    return np.clip(
        image.astype(np.float32) * factor,
        0, 255
    ).astype(np.uint8)


def add_shadow(image):
    h, w = image.shape[:2]

    gradient = np.linspace(
        0.25, 1.0, w
    )

    shadow = np.tile(gradient, (h, 1))

    return np.clip(
        image.astype(np.float32) * shadow,
        0, 255
    ).astype(np.uint8)


# =====================================
# GROUP 1: Basic QR codes
# =====================================

save("01_plain_text",
     generate_qr("Hello World"))

save("02_website",
     generate_qr("https://example.com"))

save("03_numeric",
     generate_qr("1234567890"))

save("04_email",
     generate_qr("mailto:test@example.com"))

save("05_wifi",
     generate_qr(
         "WIFI:T:WPA;S:TestNetwork;P:TestPassword;;"
     ))

save("06_long_text",
     generate_qr(
         "Custom QR Vision Scanner - "
         "Computer Vision Portfolio Project. "
         "Testing longer encoded messages."
     ))


# =====================================
# GROUP 2: Rotation
# =====================================

for number, angle in enumerate(
    [15, 30, 45, 60, 90, 180], start=7
):
    qr = generate_qr(f"Rotation {angle} degrees")

    save(
        f"{number:02d}_rotation_{angle}",
        rotate(qr, angle)
    )


# =====================================
# GROUP 3: Perspective distortion
# =====================================

save("13_perspective_light",
     perspective(
         generate_qr("Light perspective"), 0.10
     ))

save("14_perspective_medium",
     perspective(
         generate_qr("Medium perspective"), 0.20
     ))

save("15_perspective_heavy",
     perspective(
         generate_qr("Heavy perspective"), 0.35
     ))


# =====================================
# GROUP 4: Lighting conditions
# =====================================

save("16_low_light",
     adjust_brightness(
         generate_qr("Low light"), 0.40
     ))

save("17_very_low_light",
     adjust_brightness(
         generate_qr("Very low light"), 0.15
     ))

save("18_shadow",
     add_shadow(
         generate_qr("Uneven lighting")
     ))

qr = generate_qr("Low contrast")

save("19_low_contrast",
     np.clip(
         qr.astype(np.float32) * 0.25 + 100,
         0, 255
     ).astype(np.uint8))


# =====================================
# GROUP 5: Blur and noise
# =====================================

save("20_light_blur",
     cv2.GaussianBlur(
         generate_qr("Light blur"),
         (5, 5), 0
     ))

save("21_medium_blur",
     cv2.GaussianBlur(
         generate_qr("Medium blur"),
         (15, 15), 0
     ))

save("22_heavy_blur",
     cv2.GaussianBlur(
         generate_qr("Heavy blur"),
         (31, 31), 0
     ))

save("23_light_noise",
     add_noise(
         generate_qr("Light noise"), 15
     ))

save("24_medium_noise",
     add_noise(
         generate_qr("Medium noise"), 35
     ))

save("25_heavy_noise",
     add_noise(
         generate_qr("Heavy noise"), 65
     ))


# =====================================
# GROUP 6: Size and distance
# =====================================

for number, size in enumerate(
    [200, 100, 50, 25], start=26
):
    qr = generate_qr(f"Small QR {size}px")

    qr = cv2.resize(
        qr, (size, size),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.full(
        (720, 1280), 255,
        dtype=np.uint8
    )

    x = (1280 - size) // 2
    y = (720 - size) // 2

    canvas[y:y + size, x:x + size] = qr

    save(
        f"{number:02d}_small_{size}px",
        canvas
    )


# =====================================
# GROUP 7: Multiple QR codes
# =====================================

canvas = np.full(
    (720, 1280), 255,
    dtype=np.uint8
)

qr1 = generate_qr("Multiple QR - Left", 300)
qr2 = generate_qr("Multiple QR - Right", 300)

canvas[150:570, 80:500] = qr1
canvas[150:570, 780:1200] = qr2

save("30_multiple_two", canvas)


canvas = np.full(
    (1080, 1920), 255,
    dtype=np.uint8
)

positions = [
    (100, 100),
    (1400, 100),
    (750, 600)
]

for i, (x, y) in enumerate(positions):

    qr = generate_qr(
        f"Multiple QR - Code {i + 1}", 300
    )

    h, w = qr.shape[:2]

    canvas[y:y + h, x:x + w] = qr

save("31_multiple_three", canvas)


# =====================================
# GROUP 8: Combined challenges
# =====================================

qr = generate_qr("Rotation and perspective")
qr = perspective(qr, 0.20)
qr = rotate(qr, 35)

save("32_rotation_perspective", qr)


qr = generate_qr("Dark and blurry")
qr = adjust_brightness(qr, 0.35)
qr = cv2.GaussianBlur(qr, (9, 9), 0)

save("33_dark_blurry", qr)


qr = generate_qr("Perspective and noise")
qr = perspective(qr, 0.25)
qr = add_noise(qr, 35)

save("34_perspective_noise", qr)


qr = generate_qr("Extreme combined challenge")
qr = perspective(qr, 0.30)
qr = rotate(qr, 45)
qr = add_shadow(qr)
qr = add_noise(qr, 40)
qr = cv2.GaussianBlur(qr, (11, 11), 0)

save("35_extreme_combined", qr)


# =====================================
# GROUP 9: Negative tests
# =====================================

save("36_negative_blank",
     np.full((520, 520), 255, dtype=np.uint8))

save("37_negative_random_noise",
     rng.integers(
         0, 256, (520, 520), dtype=np.uint8
     ))

canvas = np.full(
    (520, 520), 255,
    dtype=np.uint8
)

for x, y in [(50, 50), (350, 50), (50, 350)]:

    cv2.rectangle(
        canvas, (x, y),
        (x + 100, y + 100), 0, -1
    )

    cv2.rectangle(
        canvas, (x + 15, y + 15),
        (x + 85, y + 85), 255, -1
    )

    cv2.rectangle(
        canvas, (x + 30, y + 30),
        (x + 70, y + 70), 0, -1
    )

save("38_negative_fake_finders", canvas)


print("\nGeneration complete!")
print("38 test images generated.")
print(f"Output directory: {OUTPUT_DIR}")
