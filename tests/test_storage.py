
import csv

import cv2
import numpy as np
import pytest

from scanner import storage


def test_save_image(
    sample_image,
    tmp_path,
    monkeypatch
):

    monkeypatch.setattr(
        storage,
        "CAPTURE_DIR",
        tmp_path
    )

    path = storage.save_image(sample_image)

    assert path.exists()
    assert path.suffix == ".png"


def test_saved_image_matches_original(
    sample_image,
    tmp_path,
    monkeypatch
):

    monkeypatch.setattr(
        storage,
        "CAPTURE_DIR",
        tmp_path
    )

    path = storage.save_image(sample_image)

    loaded = cv2.imread(str(path))

    assert np.array_equal(
        sample_image,
        loaded
    )


def test_save_invalid_image():

    with pytest.raises(ValueError):

        storage.save_image(None)


def test_export_history(
    tmp_path,
    monkeypatch
):

    monkeypatch.setattr(
        storage,
        "DATA_DIR",
        tmp_path
    )

    results = [{
        "timestamp": "2026-01-01 12:00:00",
        "text": "Hello World",
        "method": "Direct decoding",
        "detection_method": "Otsu",
        "detection_ms": 12.4,
        "decoding_ms": 8.2
    }]

    path = storage.export_scan_history(results)

    assert path.exists()

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    assert len(rows) == 1

    assert rows[0]["text"] == "Hello World"

    assert rows[0]["detection_ms"] == "12.4"


def test_export_empty_history():

    with pytest.raises(ValueError):

        storage.export_scan_history([])


@pytest.mark.parametrize("payload", [
    "=1+1",
    "+1+1",
    "-1+1",
    "@SUM(1,2)"
])
def test_csv_formula_protection(
    payload,
    tmp_path,
    monkeypatch
):

    monkeypatch.setattr(
        storage,
        "DATA_DIR",
        tmp_path
    )

    path = storage.export_scan_history([
        {"text": payload}
    ])

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    assert rows[0]["text"] == "'" + payload
