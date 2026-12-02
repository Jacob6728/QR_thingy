
import csv
import time
from pathlib import Path
from statistics import mean, median

import cv2

from scanner.qr_detector import detect_qr_codes
from scanner.decoder import QRDecoder


ROOT = Path(__file__).resolve().parent

CAPTURE_DIR = ROOT / "captures"
DATA_DIR = ROOT / "data"

DATA_DIR.mkdir(exist_ok=True)

REPETITIONS = 5


EXPECTED = {
    1: ["Hello World"],
    2: ["https://example.com"],
    3: ["1234567890"],
    4: ["mailto:test@example.com"],
    5: [
        "WIFI:T:WPA;S:TestNetwork;"
        "P:TestPassword;;"
    ],
    6: [
        "Custom QR Vision Scanner - "
        "Computer Vision Portfolio Project. "
        "Testing longer encoded messages."
    ],

    7: ["Rotation 15 degrees"],
    8: ["Rotation 30 degrees"],
    9: ["Rotation 45 degrees"],
    10: ["Rotation 60 degrees"],
    11: ["Rotation 90 degrees"],
    12: ["Rotation 180 degrees"],

    13: ["Light perspective"],
    14: ["Medium perspective"],
    15: ["Heavy perspective"],

    16: ["Low light"],
    17: ["Very low light"],
    18: ["Uneven lighting"],
    19: ["Low contrast"],

    20: ["Light blur"],
    21: ["Medium blur"],
    22: ["Heavy blur"],
    23: ["Light noise"],
    24: ["Medium noise"],
    25: ["Heavy noise"],

    26: ["Small QR 200px"],
    27: ["Small QR 100px"],
    28: ["Small QR 50px"],
    29: ["Small QR 25px"],

    30: [
        "Multiple QR - Left",
        "Multiple QR - Right"
    ],

    31: [
        "Multiple QR - Code 1",
        "Multiple QR - Code 2",
        "Multiple QR - Code 3"
    ],

    32: ["Rotation and perspective"],
    33: ["Dark and blurry"],
    34: ["Perspective and noise"],
    35: ["Extreme combined challenge"],

    36: [],
    37: [],
    38: []
}


def get_category(number):

    if number <= 6:
        return "Basic"

    if number <= 12:
        return "Rotation"

    if number <= 15:
        return "Perspective"

    if number <= 19:
        return "Lighting"

    if number <= 25:
        return "Blur and noise"

    if number <= 29:
        return "Size"

    if number <= 31:
        return "Multiple QR"

    if number <= 35:
        return "Combined"

    return "Negative"


def benchmark_image(path, decoder):

    number = int(path.name.split("_")[1])

    expected = set(EXPECTED[number])

    frame = cv2.imread(str(path))

    if frame is None:

        raise IOError(
            f"Unable to read {path.name}"
        )

    detection_times = []
    decoding_times = []
    total_times = []

    detection_counts = []
    decoded_sets = []

    detection_passes = []
    decoding_passes = []

    for _ in range(REPETITIONS):

        start_total = time.perf_counter()

        start_detection = time.perf_counter()

        detections, candidates = detect_qr_codes(
            frame
        )

        detection_ms = (
            time.perf_counter() - start_detection
        ) * 1000

        start_decoding = time.perf_counter()

        results = decoder.decode_detections(
            frame,
            detections
        )

        decoding_ms = (
            time.perf_counter() - start_decoding
        ) * 1000

        total_ms = (
            time.perf_counter() - start_total
        ) * 1000

        decoded = {
            result["text"]
            for result in results
        }

        detection_times.append(detection_ms)
        decoding_times.append(decoding_ms)
        total_times.append(total_ms)

        detection_counts.append(len(detections))
        decoded_sets.append(decoded)

        # Count-based localization check.
        detection_passes.append(
            len(detections) == len(expected)
        )

        # Exact payload comparison.
        decoding_passes.append(
            decoded == expected
        )

    decoded = decoded_sets[-1]

    return {
        "test_number": number,
        "filename": path.name,
        "category": get_category(number),

        "expected_count": len(expected),

        "detected_count": detection_counts[-1],

        "decoded_count": len(decoded),

        "correct_payload_count": len(
            expected.intersection(decoded)
        ),

        "detection_pass": all(detection_passes),

        "decoding_pass": all(decoding_passes),

        "expected_payloads": " | ".join(
            sorted(expected)
        ),

        "decoded_payloads": " | ".join(
            sorted(decoded)
        ),

        "unexpected_payloads": " | ".join(
            sorted(decoded - expected)
        ),

        "detection_ms": round(
            mean(detection_times), 3
        ),

        "decoding_ms": round(
            mean(decoding_times), 3
        ),

        "total_ms": round(
            mean(total_times), 3
        ),

        "max_total_ms": round(
            max(total_times), 3
        )
    }


def export_results(results):

    path = DATA_DIR / "benchmark_results.csv"

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()

        for result in results:

            row = result.copy()

            for field in (
                "expected_payloads",
                "decoded_payloads",
                "unexpected_payloads"
            ):

                text = str(row[field])

                if text.lstrip().startswith(
                    ("=", "+", "-", "@")
                ) or text.startswith(
                    ("\t", "\r", "\n")
                ):

                    row[field] = "'" + text

            writer.writerow(row)

    return path


def print_summary(results):

    positives = [
        result
        for result in results
        if result["expected_count"] > 0
    ]

    negatives = [
        result
        for result in results
        if result["expected_count"] == 0
    ]

    detection_passed = sum(
        result["detection_pass"]
        for result in positives
    )

    decoding_passed = sum(
        result["decoding_pass"]
        for result in positives
    )

    false_detection_images = sum(
        not result["detection_pass"]
        for result in negatives
    )

    false_decoding_images = sum(
        not result["decoding_pass"]
        for result in negatives
    )

    total_expected = sum(
        result["expected_count"]
        for result in positives
    )

    total_correct = sum(
        result["correct_payload_count"]
        for result in positives
    )

    print("\n" + "=" * 65)
    print("BENCHMARK SUMMARY")
    print("=" * 65)

    print(f"Images tested: {len(results)}")
    print(f"Runs per image: {REPETITIONS}")

    print(f"Positive images: {len(positives)}")
    print(f"Negative images: {len(negatives)}")

    print("\nACCURACY")

    if positives:

        print(
            f"Detection count success: "
            f"{detection_passed}/{len(positives)} "
            f"({detection_passed / len(positives):.1%})"
        )

        print(
            f"Exact image decoding success: "
            f"{decoding_passed}/{len(positives)} "
            f"({decoding_passed / len(positives):.1%})"
        )

    if total_expected:

        print(
            f"Correct payload recovery: "
            f"{total_correct}/{total_expected} "
            f"({total_correct / total_expected:.1%})"
        )

    if negatives:

        print(
            f"Negative detection false positives: "
            f"{false_detection_images}/{len(negatives)}"
        )

        print(
            f"Negative decoding false positives: "
            f"{false_decoding_images}/{len(negatives)}"
        )

    print("\nPERFORMANCE")

    print(
        f"Average detection: "
        f"{mean(r['detection_ms'] for r in results):.2f} ms"
    )

    print(
        f"Average decoding: "
        f"{mean(r['decoding_ms'] for r in results):.2f} ms"
    )

    print(
        f"Average pipeline time: "
        f"{mean(r['total_ms'] for r in results):.2f} ms"
    )

    print(
        f"Median image pipeline time: "
        f"{median(r['total_ms'] for r in results):.2f} ms"
    )

    print(
        f"Maximum pipeline time: "
        f"{max(r['max_total_ms'] for r in results):.2f} ms"
    )

    print("\nCATEGORY BREAKDOWN")

    categories = dict.fromkeys(
        result["category"]
        for result in results
    )

    for category in categories:

        group = [
            result
            for result in results
            if result["category"] == category
        ]

        detected = sum(
            result["detection_pass"]
            for result in group
        )

        decoded = sum(
            result["decoding_pass"]
            for result in group
        )

        print(
            f"{category:<18} "
            f"Detection: {detected}/{len(group)} "
            f"Decoding: {decoded}/{len(group)}"
        )

    print("\nUNSUCCESSFUL DECODING TESTS")

    failed = [
        result
        for result in results
        if not result["decoding_pass"]
    ]

    if not failed:

        print("None")

    for result in failed:

        print(
            f"- {result['filename']}: "
            f"recovered {result['correct_payload_count']}/"
            f"{result['expected_count']} expected payloads"
        )

    print("=" * 65)


def main():

    files = []

    for path in sorted(
        CAPTURE_DIR.glob("test_*.png")
    ):

        parts = path.name.split("_")

        if len(parts) < 3:
            continue

        if not parts[1].isdigit():
            continue

        number = int(parts[1])

        if number in EXPECTED:
            files.append(path)

    numbers = [
        int(path.name.split("_")[1])
        for path in files
    ]

    if sorted(numbers) != sorted(EXPECTED):

        print(
            "Missing or duplicate benchmark images."
        )

        print(
            "Run python generate_test_qrs.py first."
        )

        return

    decoder = QRDecoder()

    # Warm up OpenCV before measuring performance.
    warmup = cv2.imread(str(files[0]))

    if warmup is not None:

        for _ in range(3):

            detections, _ = detect_qr_codes(warmup)

            decoder.decode_detections(
                warmup,
                detections
            )

    results = []

    print("=" * 80)
    print("CUSTOM QR VISION SCANNER BENCHMARK")
    print("=" * 80)

    print(
        f"Testing {len(files)} images "
        f"with {REPETITIONS} runs each.\n"
    )

    for path in files:

        result = benchmark_image(
            path,
            decoder
        )

        results.append(result)

        detection_status = (
            "PASS"
            if result["detection_pass"]
            else "FAIL"
        )

        decoding_status = (
            "PASS"
            if result["decoding_pass"]
            else "FAIL"
        )

        print(
            f"{path.name:<38} "
            f"DET: {detection_status:<4} "
            f"DEC: {decoding_status:<4} "
            f"{result['total_ms']:>8.2f} ms"
        )

    print_summary(results)

    output = export_results(results)

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    main()
