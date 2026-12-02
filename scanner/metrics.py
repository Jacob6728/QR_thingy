
import time
from collections import deque


class PerformanceMetrics:
    """Track scanner performance using rolling averages."""

    def __init__(self, window_size=30):

        self.frame_times = deque(maxlen=window_size)
        self.detection_times = deque(maxlen=window_size)
        self.decoding_times = deque(maxlen=window_size)

        self.last_frame_time = None

    def record_frame(self):
        """Record the time between processed frames."""

        now = time.perf_counter()

        if self.last_frame_time is not None:

            elapsed = now - self.last_frame_time

            if elapsed > 0:
                self.frame_times.append(elapsed)

        self.last_frame_time = now

    def record_detection(self, elapsed):
        """Record detection time in milliseconds."""

        self.detection_times.append(elapsed * 1000)

    def record_decoding(self, elapsed):
        """Record decoding time in milliseconds."""

        self.decoding_times.append(elapsed * 1000)

    @staticmethod
    def average(values):

        if not values:
            return 0.0

        return sum(values) / len(values)

    def get_fps(self):

        average_time = self.average(self.frame_times)

        if average_time == 0:
            return 0.0

        return 1 / average_time

    def get_detection_ms(self):

        return self.average(self.detection_times)

    def get_decoding_ms(self):

        return self.average(self.decoding_times)

    def reset(self):

        self.frame_times.clear()
        self.detection_times.clear()
        self.decoding_times.clear()

        self.last_frame_time = None
