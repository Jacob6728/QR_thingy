
import math
from itertools import combinations

import cv2
import numpy as np

from scanner.finder_patterns import find_finder_patterns
from scanner.preprocessing import detection_thresholds


def distance(p1, p2):
    """Calculate Euclidean distance."""

    return math.hypot(
        p2[0] - p1[0],
        p2[1] - p1[1]
    )


def group_finder_patterns(candidates):
    """Group and rank possible QR finder patterns."""

    groups = []

    # Limit combinations to control processing time.
    candidates = candidates[:20]

    for triple in combinations(candidates, 3):

        centers = [item["center"] for item in triple]

        d01 = distance(centers[0], centers[1])
        d02 = distance(centers[0], centers[2])
        d12 = distance(centers[1], centers[2])

        a, b, c = sorted([d01, d02, d12])

        if a == 0 or b == 0:
            continue

        sizes = [item["size"] for item in triple]

        if min(sizes) == 0:
            continue

        average_size = np.mean(sizes)

        # Finder patterns must be sufficiently separated.
        if a < 1.3 * average_size:
            continue

        pythagorean_error = abs(
            a * a + b * b - c * c
        ) / (c * c)

        if pythagorean_error > 0.65:
            continue

        side_error = abs(a - b) / max(a, b)

        if side_error > 0.55:
            continue

        size_ratio = max(sizes) / min(sizes)

        if size_ratio > 2.5:
            continue

        score = (
            pythagorean_error
            + side_error
            + 0.3 * (size_ratio - 1)
            + np.mean([
                item["score"] for item in triple
            ])
        )

        groups.append({
            "patterns": triple,
            "score": float(score)
        })

    groups.sort(key=lambda item: item["score"])

    return groups


def order_finder_patterns(group):
    """Identify TL, TR and BL finder patterns."""

    points = np.array(
        [item["center"] for item in group],
        dtype=np.float32
    )

    pairs = [
        (0, 1, distance(points[0], points[1])),
        (0, 2, distance(points[0], points[2])),
        (1, 2, distance(points[1], points[2]))
    ]

    i, j, _ = max(
        pairs,
        key=lambda pair: pair[2]
    )

    k = next(
        index for index in range(3)
        if index not in (i, j)
    )

    tl = group[k]
    tr = group[i]
    bl = group[j]

    u = points[i] - points[k]
    v = points[j] - points[k]

    cross = u[0] * v[1] - u[1] * v[0]

    if cross < 0:
        tr, bl = bl, tr

    return tl, tr, bl


def line_intersection(p1, p2, p3, p4):
    """Calculate the intersection of two lines."""

    r = p2 - p1
    s = p4 - p3

    denominator = r[0] * s[1] - r[1] * s[0]

    if abs(denominator) < 1e-6:
        return None

    delta = p3 - p1

    t = (
        delta[0] * s[1]
        - delta[1] * s[0]
    ) / denominator

    return p1 + t * r


def order_quad(quad, u, v):
    """Order finder corners relative to QR orientation."""

    center = np.mean(quad, axis=0)
    relative = quad - center

    basis = np.column_stack((u, v))

    if abs(np.linalg.det(basis)) < 1e-6:
        return None

    coordinates = np.linalg.solve(
        basis,
        relative.T
    ).T

    x = coordinates[:, 0]
    y = coordinates[:, 1]

    indices = [
        np.argmin(x + y),
        np.argmax(x - y),
        np.argmax(x + y),
        np.argmin(x - y)
    ]

    if len(set(indices)) != 4:
        return None

    return quad[indices]


def estimate_qr_corners(group):
    """Estimate outer QR boundaries using finder contours."""

    tl, tr, bl = order_finder_patterns(group)

    a = np.array(tl["center"], dtype=np.float32)
    b = np.array(tr["center"], dtype=np.float32)
    c = np.array(bl["center"], dtype=np.float32)

    u = b - a
    v = c - a

    u_length = np.linalg.norm(u)
    v_length = np.linalg.norm(v)

    if u_length == 0 or v_length == 0:
        return None

    u /= u_length
    v /= v_length

    tl_quad = order_quad(tl["quad"], u, v)
    tr_quad = order_quad(tr["quad"], u, v)
    bl_quad = order_quad(bl["quad"], u, v)

    # Initial affine approximation.
    padding = np.mean([
        item["size"] for item in group
    ]) / 2

    fallback = np.array([
        a - padding * u - padding * v,
        b + padding * u - padding * v,
        b + c - a + padding * u + padding * v,
        c - padding * u + padding * v
    ], dtype=np.float32)

    if any(quad is None for quad in (
        tl_quad,
        tr_quad,
        bl_quad
    )):
        return fallback

    # Use the actual outer finder pattern corners.
    corner_tl = tl_quad[0]
    corner_tr = tr_quad[1]
    corner_bl = bl_quad[3]

    # Intersect the extended right and bottom edges.
    corner_br = line_intersection(
        tr_quad[1],
        tr_quad[2],
        bl_quad[3],
        bl_quad[2]
    )

    if corner_br is None:
        return fallback

    # Reject extreme intersections.
    if np.linalg.norm(
        corner_br - fallback[2]
    ) > 0.45 * max(u_length, v_length):
        return fallback

    corners = np.array([
        corner_tl,
        corner_tr,
        corner_br,
        corner_bl
    ], dtype=np.float32)

    if not cv2.isContourConvex(corners):
        return fallback

    if cv2.contourArea(corners) < 100:
        return fallback

    return corners


def polygon_iou(first, second):
    """Calculate overlap between two convex polygons."""

    first = first.astype(np.float32)
    second = second.astype(np.float32)

    area_first = cv2.contourArea(first)
    area_second = cv2.contourArea(second)

    intersection, _ = cv2.intersectConvexConvex(
        first,
        second
    )

    union = area_first + area_second - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def remove_duplicate_detections(detections):
    """Keep the best detection for overlapping QR regions."""

    detections.sort(key=lambda item: item["score"])

    unique = []

    for detection in detections:

        duplicate = any(
            polygon_iou(
                detection["corners"],
                existing["corners"]
            ) > 0.5
            for existing in unique
        )

        if not duplicate:
            unique.append(detection)

    return unique


def detect_qr_codes(frame):
    """Detect QR codes using multiple scales and thresholds."""

    height, width = frame.shape[:2]

    base_scale = min(
        1.0,
        960 / max(height, width)
    )

    scales = [
        base_scale,
        base_scale * 0.65
    ]

    best_candidates = []

    for scale in scales:

        if scale == 1.0:
            resized = frame
        else:
            resized = cv2.resize(
                frame,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA
            )

        scale_x = resized.shape[1] / width
        scale_y = resized.shape[0] / height

        coordinate_scale = np.array(
            [scale_x, scale_y],
            dtype=np.float32
        )

        for method, binary in detection_thresholds(resized):

            candidates = find_finder_patterns(binary)
            groups = group_finder_patterns(candidates)

            # Convert candidate coordinates back to the
            # original image resolution.
            for candidate in candidates:

                candidate["center"] = tuple(
                    np.array(candidate["center"])
                    / coordinate_scale
                )

                candidate["size"] /= (
                    (scale_x + scale_y) / 2
                )

                candidate["quad"] = (
                    candidate["quad"] / coordinate_scale
                )

                candidate["contour"] = (
                    candidate["contour"] / coordinate_scale
                ).astype(np.float32)

            if len(candidates) > len(best_candidates):
                best_candidates = candidates

            detections = []

            for group in groups:

                corners = estimate_qr_corners(
                    group["patterns"]
                )

                if corners is None:
                    continue

                detections.append({
                    "corners": corners,
                    "finder_patterns": group["patterns"],
                    "score": group["score"],
                    "method": method,
                    "scale": scale
                })

            if detections:
                return (
                    remove_duplicate_detections(detections),
                    candidates
                )

    return [], best_candidates
