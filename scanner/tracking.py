
import time

import numpy as np


class QRTracker:
    """Temporarily retain and smooth QR detections."""

    def __init__(
        self,
        retention_time=0.20,
        smoothing=0.35
    ):
        self.retention_time = retention_time
        self.smoothing = smoothing

        self.last_detections = []
        self.last_seen = None

    def reset(self):
        """Clear all previous detections."""

        self.last_detections = []
        self.last_seen = None

    def update(self, detections):
        """Update tracking using the current frame."""

        now = time.monotonic()

        if detections:

            updated = []
            used_indices = set()

            for detection in detections:

                current = detection.copy()

                current_corners = np.array(
                    detection["corners"],
                    dtype=np.float32
                )

                current_center = np.mean(
                    current_corners,
                    axis=0
                )

                closest = None
                closest_index = None
                closest_distance = float("inf")

                for index, previous in enumerate(
                    self.last_detections
                ):

                    if index in used_indices:
                        continue

                    previous_center = np.mean(
                        previous["corners"],
                        axis=0
                    )

                    separation = np.linalg.norm(
                        current_center - previous_center
                    )

                    if separation < closest_distance:
                        closest_distance = separation
                        closest = previous
                        closest_index = index

                size = np.linalg.norm(
                    current_corners[1]
                    - current_corners[0]
                )

                if (
                    closest is not None
                    and closest_distance < 0.5 * size
                ):

                    previous_corners = closest["corners"]

                    # Avoid smoothing mismatched corner order.
                    alignment_error = np.mean(
                        np.linalg.norm(
                            current_corners - previous_corners,
                            axis=1
                        )
                    )

                    if alignment_error < 0.5 * size:

                        current_corners = (
                            self.smoothing * current_corners
                            + (1 - self.smoothing)
                            * previous_corners
                        )

                        used_indices.add(closest_index)

                current["corners"] = current_corners
                current["stale"] = False

                updated.append(current)

            self.last_detections = updated
            self.last_seen = now

            return updated

        # Keep the previous detection briefly if the
        # detector misses the current frame.
        if (
            self.last_seen is not None
            and now - self.last_seen <= self.retention_time
        ):

            return [
                dict(detection, stale=True)
                for detection in self.last_detections
            ]

        self.reset()

        return []
