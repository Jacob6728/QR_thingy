
import cv2
import numpy as np


def is_square(contour):
    """Check if a contour resembles a square."""

    perimeter = cv2.arcLength(contour, True)

    if perimeter == 0:
        return False

    approx = cv2.approxPolyDP(
        contour, 0.02 * perimeter, True
    )

    if len(approx) != 4:
        return False

    if not cv2.isContourConvex(approx):
        return False

    rect = cv2.minAreaRect(approx)
    w, h = rect[1]

    if min(w, h) == 0:
        return False

    aspect_ratio = min(w, h) / max(w, h)

    return aspect_ratio >= 0.7


def find_finder_patterns(binary_image):
    """Detect potential QR finder patterns."""

    contours, hierarchy = cv2.findContours(
        binary_image,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    if hierarchy is None:
        return candidates

    hierarchy = hierarchy[0]

    for i, contour in enumerate(contours):

        if not is_square(contour):
            continue

        area = cv2.contourArea(contour)

        if area < 100:
            continue

        # Finder patterns contain nested squares.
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

        if area == 0 or child_area == 0:
            continue

        child_ratio = child_area / area
        grandchild_ratio = grandchild_area / child_area

        if not (0.1 <= child_ratio <= 0.8):
            continue

        if not (0.1 <= grandchild_ratio <= 0.8):
            continue

        moments = cv2.moments(contour)

        if moments["m00"] == 0:
            continue

        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])

        rect = cv2.minAreaRect(contour)
        w, h = rect[1]

        size = (w + h) / 2

        candidates.append({
            "center": (cx, cy),
            "size": size,
            "contour": contour
        })

    # Remove overlapping finder pattern candidates.
    unique_candidates = []

    candidates.sort(
        key=lambda item: item["size"],
        reverse=True
    )

    for candidate in candidates:

        center = np.array(candidate["center"])

        duplicate = False

        for existing in unique_candidates:

            existing_center = np.array(
                existing["center"]
            )

            separation = np.linalg.norm(
                center - existing_center
            )

            if separation < 0.25 * min(
                candidate["size"],
                existing["size"]
            ):
                duplicate = True
                break

        if not duplicate:
            unique_candidates.append(candidate)

    return unique_candidates
