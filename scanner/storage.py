
import csv
from datetime import datetime
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CAPTURE_DIR = PROJECT_ROOT / "captures"
DATA_DIR = PROJECT_ROOT / "data"


def generate_timestamp():
    """Generate a filename-safe timestamp."""

    return datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )


def save_image(image, prefix="capture"):
    """Save an image to the captures directory."""

    if image is None or image.size == 0:
        raise ValueError("No valid image available.")

    CAPTURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = (
        f"{prefix}_{generate_timestamp()}.png"
    )

    path = CAPTURE_DIR / filename

    success = cv2.imwrite(str(path), image)

    if not success:
        raise IOError("Unable to save image.")

    return path


def export_scan_history(results):
    """Export decoded QR results to a CSV file."""

    if not results:
        raise ValueError("No scan results to export.")

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = (
        f"scan_history_{generate_timestamp()}.csv"
    )

    path = DATA_DIR / filename

    fieldnames = [
        "timestamp",
        "text",
        "method",
        "detection_method",
        "detection_ms",
        "decoding_ms"
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in results:

            row = {
                field: result.get(field, "")
                for field in fieldnames
            }

            # Prevent spreadsheet formula execution
            # when opening untrusted QR content.
            text = str(row["text"])

            if text.lstrip().startswith(
                ("=", "+", "-", "@")
            ) or text.startswith(("\t", "\r", "\n")):

                row["text"] = "'" + text

            writer.writerow(row)

    return path
