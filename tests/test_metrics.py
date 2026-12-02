
import pytest

from scanner.metrics import PerformanceMetrics


def test_initial_metrics():

    metrics = PerformanceMetrics()

    assert metrics.get_fps() == 0
    assert metrics.get_detection_ms() == 0
    assert metrics.get_decoding_ms() == 0


def test_detection_time_conversion():

    metrics = PerformanceMetrics()

    metrics.record_detection(0.025)

    assert metrics.get_detection_ms() == pytest.approx(25)


def test_decoding_time_conversion():

    metrics = PerformanceMetrics()

    metrics.record_decoding(0.010)

    assert metrics.get_decoding_ms() == pytest.approx(10)


def test_detection_average():

    metrics = PerformanceMetrics()

    metrics.record_detection(0.010)
    metrics.record_detection(0.020)
    metrics.record_detection(0.030)

    assert metrics.get_detection_ms() == pytest.approx(20)


def test_fps_calculation():

    metrics = PerformanceMetrics()

    metrics.frame_times.extend([
        0.05,
        0.05,
        0.05
    ])

    assert metrics.get_fps() == pytest.approx(20)


def test_rolling_window():

    metrics = PerformanceMetrics(
        window_size=3
    )

    for value in range(10):

        metrics.record_detection(
            value / 1000
        )

    assert len(metrics.detection_times) == 3

    assert metrics.get_detection_ms() == pytest.approx(8)


def test_metrics_reset():

    metrics = PerformanceMetrics()

    metrics.record_detection(0.025)
    metrics.record_decoding(0.010)

    metrics.frame_times.append(0.05)

    metrics.reset()

    assert metrics.get_fps() == 0
    assert metrics.get_detection_ms() == 0
    assert metrics.get_decoding_ms() == 0

    assert metrics.last_frame_time is None
