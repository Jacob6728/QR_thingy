
import cv2
import numpy as np


def approximate_quad(contour):
    """Approximate a contour as a quadrilateral."""

    perimeter = cv2.arcLength(contour, True)

    if perimeter == 0:
        return None

    for epsilon in (0.02, 0.035, 0.05):

        approx = cv2.approxPolyDP(
            contour,
            epsilon * perimeter,
            True
        )

        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)

    return None


def is_square(contour):
    """Check whether a contour resembles a square."""

    quad = approximate_quad(contour)

    if quad is None:
        return False

    rect = cv2.minAreaRect(contour)
    w, h = rect[1]

    if min(w, h) == 0:
        return False

    aspect_ratio = min(w, h) / max(w, h)

    if aspect_ratio < 0.40:
        return False

    rectangle_area = w * h
    contour_area = cv2.contourArea(contour)

    return contour_area / rectangle_area >= 0.55


def contour_center(contour):
    """Calculate a contour's centroid."""

    moments = cv2.moments(contour)

    if moments["m00"] == 0:
        return None

    return np.array([
        moments["m10"] / moments["m00"],
        moments["m01"] / moments["m00"]
    ], dtype=np.float32)


def find_finder_patterns(binary_image):
    """Detect and score potential QR finder patterns."""

    contours, hierarchy = cv2.findContours(
        binary_image,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None:
        return []

    hierarchy = hierarchy[0]
    candidates = []

    for i, contour in enumerate(contours):

        area = cv2.contourArea(contour)

        if area < 64:
            continue

        if not is_square(contour):
            continue

        child_index = hierarchy[i][2]

        if child_index == -1:
            continue

        grandchild_index = hierarchy[child_index][2]

        if grandchild_index == -1:
            continue

        child = contours[child_index]
        grandchild = contours[grandchild_index]

        if not is_square(child):
            continue

        if not is_square(grandchild):
            continue

        child_area = cv2.contourArea(child)
        grandchild_area = cv2.contourArea(grandchild)

        if child_area == 0:
            continue

        child_ratio = child_area / area
        grandchild_ratio = grandchild_area / child_area

        if not 0.20 <= child_ratio <= 0.80:
            continue

        if not 0.10 <= grandchild_ratio <= 0.70:
            continue

        center = contour_center(contour)
        child_center = contour_center(child)
        grandchild_center = contour_center(grandchild)

        if any(point is None for point in (
            center,
            child_center,
            grandchild_center
        )):
            continue

        rect = cv2.minAreaRect(contour)
        w, h = rect[1]
        size = (w + h) / 2

        # Nested finder squares should share a center.
        center_error = (
            np.linalg.norm(center - child_center)
            + np.linalg.norm(center - grandchild_center)
        ) / size

        if center_error > 0.25:
            continue

        # Expected finder pattern area ratios:
        # Outer square: 7 x 7
        # Middle square: 5 x 5
        # Inner square: 3 x 3
        ratio_error = (
            abs(child_ratio - 25 / 49)
            + abs(grandchild_ratio - 9 / 25)
        )

        score = ratio_error + center_error

        candidates.append({
            "center": tuple(center),
            "size": size,
            "contour": contour,
            "quad": approximate_quad(contour),
            "score": float(score)
        })

    # Lower scores represent better finder patterns.
    candidates.sort(key=lambda item: item["score"])

    unique_candidates = []

    for candidate in candidates:

        center = np.array(candidate["center"])
        duplicate = False

        for existing in unique_candidates:

            separation = np.linalg.norm(
                center - np.array(existing["center"])
            )

            if separation < 0.35 * min(
                candidate["size"],
                existing["size"]
            ):
                duplicate = True
                break

        if not duplicate:
            unique_candidates.append(candidate)

    return unique_candidates
