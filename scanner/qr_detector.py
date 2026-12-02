
import math
from itertools import combinations

import cv2
import numpy as np

from scanner.finder_patterns import find_finder_patterns
from scanner.preprocessing import process_frame


def distance(p1, p2):
    """Calculate Euclidean distance between two points."""

    return math.hypot(
        p2[0] - p1[0],
        p2[1] - p1[1]
    )


def group_finder_patterns(candidates):
    """Group finder patterns into possible QR codes."""

    groups = []

    for triple in combinations(candidates, 3):

        centers = [
            item["center"] for item in triple
        ]

        d01 = distance(centers[0], centers[1])
        d02 = distance(centers[0], centers[2])
        d12 = distance(centers[1], centers[2])

        a, b, c = sorted([d01, d02, d12])

        if a == 0 or b == 0:
            continue

        # Check for an approximate right triangle.
        pythagorean_error = abs(
            (a * a + b * b) - c * c
        ) / (c * c)

        if pythagorean_error > 0.25:
            continue

        # Check that the shorter sides are similar.
        if abs(a - b) / max(a, b) > 0.30:
            continue

        sizes = [
            item["size"] for item in triple
        ]

        if min(sizes) == 0:
            continue

        if max(sizes) / min(sizes) > 1.8:
            continue

        groups.append(triple)

    return groups


def estimate_qr_corners(group):
    """Estimate the four outer corners of a QR code."""

    points = np.array(
        [item["center"] for item in group],
        dtype=np.float32
    )

    # Calculate distances between all three centers.
    pairs = [
        (0, 1, distance(points[0], points[1])),
        (0, 2, distance(points[0], points[2])),
        (1, 2, distance(points[1], points[2]))
    ]

    # The longest side is the triangle's hypotenuse.
    i, j, _ = max(
        pairs,
        key=lambda pair: pair[2]
    )

    # The remaining point is the right-angle vertex.
    k = next(
        index for index in range(3)
        if index not in (i, j)
    )

    top_left = points[k]
    top_right = points[i]
    bottom_left = points[j]

    # Establish consistent corner orientation.
    u = top_right - top_left
    v = bottom_left - top_left

    cross_product = (
        u[0] * v[1] - u[1] * v[0]
    )

    if cross_product < 0:
        top_right, bottom_left = (
            bottom_left, top_right
        )

    # Estimate the missing fourth center.
    bottom_right = (
        top_right + bottom_left - top_left
    )

    # Calculate the horizontal and vertical vectors.
    u = top_right - top_left
    v = bottom_left - top_left

    u_length = np.linalg.norm(u)
    v_length = np.linalg.norm(v)

    if u_length == 0 or v_length == 0:
        return None

    u_unit = u / u_length
    v_unit = v / v_length

    # Estimate the distance from a finder pattern
    # center to its outer boundary.
    average_size = np.mean(
        [item["size"] for item in group]
    )

    padding = average_size / 2

    # Expand from finder centers to QR boundaries.
    corner_tl = (
        top_left
        - padding * u_unit
        - padding * v_unit
    )

    corner_tr = (
        top_right
        + padding * u_unit
        - padding * v_unit
    )

    corner_br = (
        bottom_right
        + padding * u_unit
        + padding * v_unit
    )

    corner_bl = (
        bottom_left
        - padding * u_unit
        + padding * v_unit
    )

    return np.array(
        [
            corner_tl,
            corner_tr,
            corner_br,
            corner_bl
        ],
        dtype=np.float32
    )



def detect_qr_codes(frame):
    """Detect QR codes using multiple thresholding methods."""

    stages = process_frame(frame)

    best_candidates = []

    threshold_methods = [
        "Threshold",
        "Otsu Threshold"
    ]

    for method in threshold_methods:

        binary = stages[method]
        binary = cv2.bitwise_not(binary)

        candidates = find_finder_patterns(binary)
        groups = group_finder_patterns(candidates)

        if len(candidates) > len(best_candidates):
            best_candidates = candidates

        detections = []

        for group in groups:

            corners = estimate_qr_corners(group)

            if corners is None:
                continue

            detections.append({
                "corners": corners,
                "finder_patterns": group
            })

        if detections:
            return detections, candidates

    return [], best_candidates

