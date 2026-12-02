
import cv2
import numpy as np
import time

from datetime import datetime

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QFileDialog,
    QMessageBox,
    QApplication,
    QPlainTextEdit,
    QGroupBox,
    QDoubleSpinBox,
    QFormLayout,
    QSizePolicy
)

from scanner.camera import Camera
from scanner.decoder import QRDecoder
from scanner.preprocessing import process_frame
from scanner.qr_detector import detect_qr_codes
from scanner.perspective import (
    rectify_qr,
    prepare_rectified_qr
)
from scanner.tracking import QRTracker
from scanner.metrics import PerformanceMetrics
from scanner.storage import (
    save_image,
    export_scan_history
)


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Custom QR Vision Scanner")
        self.resize(1280, 850)

        self.camera = Camera()
        self.tracker = QRTracker()

        self.decoder = QRDecoder()

        self.metrics = PerformanceMetrics()

        self.last_detection_ms = 0.0
        self.last_decoding_ms = 0.0

        self.decoded_results = []
        self.seen_payloads = set()

        self.last_decode_attempt = 0.0
        self.decode_interval = 0.25

        self.current_frame = None
        self.current_detections = []
        self.current_candidates = []
        self.last_rectified = None

        self.detection_dirty = True

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)

        self.setup_ui()

    def setup_ui(self):

        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        layout = QVBoxLayout(central_widget)

        title = QLabel("Custom QR Vision Scanner")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(
            "font-size: 24px; font-weight: bold;"
        )

        layout.addWidget(title)

        controls = QHBoxLayout()

        self.start_button = QPushButton("Start Camera")
        self.start_button.clicked.connect(self.start_camera)
        controls.addWidget(self.start_button)

        self.stop_button = QPushButton("Stop Camera")
        self.stop_button.clicked.connect(self.stop_camera)
        controls.addWidget(self.stop_button)

        self.upload_button = QPushButton("Upload Image")
        self.upload_button.clicked.connect(self.upload_image)
        controls.addWidget(self.upload_button)

        self.mode_selector = QComboBox()

        self.mode_selector.addItems([
            "Original",
            "Grayscale",
            "Gaussian Blur",
            "Threshold",
            "Otsu Threshold",
            "QR Detection",
            "Perspective Corrected",
            "Rectified Binary"
        ])

        self.mode_selector.currentTextChanged.connect(
            self.refresh_preview
        )

        controls.addWidget(self.mode_selector)

        layout.addLayout(controls)


        metrics_group = QGroupBox("Performance Metrics")

        metrics_layout = QHBoxLayout(metrics_group)

        self.fps_label = QLabel("FPS: --")

        self.detection_time_label = QLabel(
            "Detection: -- ms"
        )

        self.decoding_time_label = QLabel(
            "Decoding: -- ms"
        )

        self.method_label = QLabel(
            "Method: --"
        )

        self.scale_label = QLabel(
            "Scale: --"
        )

        for label in (
            self.fps_label,
            self.detection_time_label,
            self.decoding_time_label,
            self.method_label,
            self.scale_label
        ):

            label.setStyleSheet(
                "font-size: 14px; font-weight: bold;"
            )

            metrics_layout.addWidget(label)

        layout.addWidget(metrics_group)


        self.image_label = QLabel("Camera not started")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(640, 420)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

        self.image_label.setStyleSheet(
            "background-color: #202020; color: white;"
        )

        layout.addWidget(self.image_label, stretch=1)

        self.status_label = QLabel("Status: Ready")
        layout.addWidget(self.status_label)

        self.detection_label = QLabel("QR codes detected: 0")
        layout.addWidget(self.detection_label)


        results_title = QLabel("Decoded QR Content")

        results_title.setStyleSheet(
            "font-size: 16px; font-weight: bold;"
        )

        layout.addWidget(results_title)

        self.result_display = QPlainTextEdit()
        self.result_display.setReadOnly(True)

        self.result_display.setPlaceholderText(
            "Decoded QR information will appear here..."
        )

        self.result_display.setMaximumHeight(180)

        layout.addWidget(self.result_display)

        result_controls = QHBoxLayout()

        self.copy_button = QPushButton("Copy Results")

        self.copy_button.clicked.connect(
            self.copy_results
        )

        result_controls.addWidget(self.copy_button)

        self.clear_button = QPushButton("Clear Results")

        self.clear_button.clicked.connect(
            self.clear_results
        )

        result_controls.addWidget(self.clear_button)

        layout.addLayout(result_controls)

        capture_controls = QHBoxLayout()

        self.capture_button = QPushButton(
            "Capture Frame"
        )

        self.capture_button.clicked.connect(
            self.capture_frame
        )

        capture_controls.addWidget(
            self.capture_button
        )

        self.save_rectified_button = QPushButton(
            "Save Rectified QR"
        )

        self.save_rectified_button.clicked.connect(
            self.save_rectified
        )

        capture_controls.addWidget(
            self.save_rectified_button
        )

        self.export_button = QPushButton(
            "Export Scan History"
        )

        self.export_button.clicked.connect(
            self.export_history
        )

        capture_controls.addWidget(
            self.export_button
        )

        layout.addLayout(capture_controls)


        self.decode_label = QLabel(
            "Unique QR results: 0"
        )

        layout.addWidget(self.decode_label)


        settings_group = QGroupBox("Scanner Settings")

        settings_layout = QFormLayout(settings_group)

        self.retention_input = QDoubleSpinBox()

        self.retention_input.setRange(0.0, 1.0)
        self.retention_input.setSingleStep(0.05)
        self.retention_input.setDecimals(2)
        self.retention_input.setSuffix(" s")

        self.retention_input.setValue(
            self.tracker.retention_time
        )

        self.retention_input.valueChanged.connect(
            self.update_settings
        )

        settings_layout.addRow(
            "Detection retention:",
            self.retention_input
        )

        self.smoothing_input = QDoubleSpinBox()

        self.smoothing_input.setRange(0.05, 1.0)
        self.smoothing_input.setSingleStep(0.05)
        self.smoothing_input.setDecimals(2)

        self.smoothing_input.setValue(
            self.tracker.smoothing
        )

        self.smoothing_input.valueChanged.connect(
            self.update_settings
        )

        settings_layout.addRow(
            "Corner smoothing:",
            self.smoothing_input
        )

        self.decode_interval_input = QDoubleSpinBox()

        self.decode_interval_input.setRange(0.05, 2.0)
        self.decode_interval_input.setSingleStep(0.05)
        self.decode_interval_input.setDecimals(2)
        self.decode_interval_input.setSuffix(" s")

        self.decode_interval_input.setValue(
            self.decode_interval
        )

        self.decode_interval_input.valueChanged.connect(
            self.update_settings
        )

        settings_layout.addRow(
            "Decode interval:",
            self.decode_interval_input
        )

        reset_settings_button = QPushButton(
            "Reset Settings"
        )

        reset_settings_button.clicked.connect(
            self.reset_settings
        )

        settings_layout.addRow(reset_settings_button)

        layout.addWidget(settings_group)


        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #181b20;
                color: #e5e7eb;
                font-size: 13px;
            }

            QLabel {
                color: #e5e7eb;
            }

            QPushButton {
                background-color: #303640;
                border: 1px solid #444b56;
                border-radius: 6px;
                padding: 8px 14px;
            }

            QPushButton:hover {
                background-color: #414956;
            }

            QPushButton:pressed {
                background-color: #242932;
            }

            QComboBox, QDoubleSpinBox {
                background-color: #252a32;
                border: 1px solid #444b56;
                border-radius: 5px;
                padding: 6px;
            }

            QPlainTextEdit {
                background-color: #111318;
                border: 1px solid #444b56;
                border-radius: 6px;
                padding: 8px;
                font-family: Consolas;
            }

            QGroupBox {
                border: 1px solid #444b56;
                border-radius: 7px;
                margin-top: 12px;
                padding: 10px;
                font-weight: bold;
            }

            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 5px;
            }
        """)




    def update_settings(self):
        """Apply scanner settings immediately."""

        self.tracker.retention_time = (
            self.retention_input.value()
        )

        self.tracker.smoothing = (
            self.smoothing_input.value()
        )

        self.decode_interval = (
            self.decode_interval_input.value()
        )


    def reset_settings(self):
        """Restore default scanner settings."""

        self.retention_input.setValue(0.20)

        self.smoothing_input.setValue(0.35)

        self.decode_interval_input.setValue(0.25)

        self.update_settings()

        self.status_label.setText(
            "Status: Default settings restored"
        )

    def reset_detection(self):

        self.tracker.reset()

        self.current_detections = []
        self.current_candidates = []
        self.last_rectified = None

        self.detection_dirty = True

        self.last_decode_attempt = 0.0

        self.detection_label.setText(
            "QR codes detected: 0"
        )

    def start_camera(self):

        self.stop_camera()
        self.current_frame = None

        try:
            self.camera.start()

        except RuntimeError as error:

            QMessageBox.warning(
                self,
                "Camera Error",
                str(error)
            )

            return

        self.timer.start(33)

        self.status_label.setText(
            "Status: Camera running"
        )

    def stop_camera(self):

        self.timer.stop()
        self.camera.stop()

        self.reset_detection()

        self.metrics.reset()

        self.last_detection_ms = 0.0
        self.last_decoding_ms = 0.0

        self.update_metrics_display()

        self.status_label.setText(
            "Status: Camera stopped"
        )

    
    def update_frame(self):

        frame = self.camera.read_frame()

        if frame is None:
            self.stop_camera()
            return

        self.current_frame = frame
        self.detection_dirty = True

        self.refresh_preview()

        self.metrics.record_frame()
        self.update_metrics_display()


    def upload_image(self):

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select an image",
            "",
            "Images (*.png *.jpg *.jpeg)"
        )

        if not file_path:
            return

        frame = cv2.imread(file_path)

        if frame is None:

            QMessageBox.warning(
                self,
                "Image Error",
                "Unable to read the selected image."
            )

            return

        self.stop_camera()

        self.current_frame = frame
        self.detection_dirty = True

        self.refresh_preview()

        self.status_label.setText(
            "Status: Image loaded"
        )

    
    def update_metrics_display(self):
        """Update performance statistics in the GUI."""

        fps = self.metrics.get_fps()

        detection_ms = (
            self.metrics.get_detection_ms()
        )

        decoding_ms = (
            self.metrics.get_decoding_ms()
        )

        if self.timer.isActive():

            self.fps_label.setText(
                f"FPS: {fps:.1f}"
            )

        else:

            self.fps_label.setText("FPS: --")

        self.detection_time_label.setText(
            f"Detection: {detection_ms:.2f} ms"
            if self.metrics.detection_times
            else "Detection: -- ms"
        )

        self.decoding_time_label.setText(
            f"Decoding: {decoding_ms:.2f} ms"
            if self.metrics.decoding_times
            else "Decoding: -- ms"
        )

        fresh_detections = [
            detection
            for detection in self.current_detections
            if not detection.get("stale", False)
        ]

        if fresh_detections:

            best = min(
                fresh_detections,
                key=lambda item: item.get("score", 0)
            )

            method = best.get("method", "Unknown")
            scale = best.get("scale", 1.0)

            self.method_label.setText(
                f"Method: {method}"
            )

            self.scale_label.setText(
                f"Scale: {scale:.2f}"
            )

        else:

            self.method_label.setText("Method: --")
            self.scale_label.setText("Scale: --")

    def update_detections(self):
        """Run detection and measure processing time."""

        if not self.detection_dirty:
            return

        start_time = time.perf_counter()

        detections, candidates = detect_qr_codes(
            self.current_frame
        )

        elapsed = time.perf_counter() - start_time

        self.metrics.record_detection(elapsed)

        self.last_detection_ms = elapsed * 1000

        self.current_candidates = candidates

        if self.timer.isActive():

            self.current_detections = self.tracker.update(
                detections
            )

        else:

            self.current_detections = detections

        self.detection_dirty = False

        fresh_count = sum(
            not detection.get("stale", False)
            for detection in self.current_detections
        )

        held_count = (
            len(self.current_detections) - fresh_count
        )

        self.detection_label.setText(
            f"QR codes detected: {fresh_count} | "
            f"Held: {held_count} | "
            f"Finder candidates: {len(candidates)}"
        )

        self.decode_current_detections()

        self.update_metrics_display()


    
    
    def decode_current_detections(self):
        """Decode fresh QR codes and record scan history."""

        if self.current_frame is None:
            return

        fresh_detections = [
            detection
            for detection in self.current_detections
            if not detection.get("stale", False)
        ]

        if not fresh_detections:
            return

        now = time.monotonic()

        if self.timer.isActive():

            if (
                now - self.last_decode_attempt
                < self.decode_interval
            ):
                return

        self.last_decode_attempt = now

        for detection in fresh_detections:

            start_time = time.perf_counter()

            result = self.decoder.decode_detection(
                self.current_frame,
                detection
            )

            elapsed = time.perf_counter() - start_time

            self.metrics.record_decoding(elapsed)

            self.last_decoding_ms = elapsed * 1000

            if result is None:
                continue

            text = result["text"]

            if text in self.seen_payloads:
                continue

            self.seen_payloads.add(text)

            result["corners"] = detection["corners"]

            result["timestamp"] = datetime.now().isoformat(
                sep=" ",
                timespec="seconds"
            )

            result["detection_method"] = detection.get(
                "method",
                "Unknown"
            )

            result["detection_ms"] = round(
                self.last_detection_ms,
                3
            )

            result["decoding_ms"] = round(
                self.last_decoding_ms,
                3
            )

            self.decoded_results.append(result)

            result_number = len(self.decoded_results)

            self.result_display.appendPlainText(
                f"QR #{result_number}\n"
                f"Time: {result['timestamp']}\n"
                f"Content: {text}\n"
                f"Detection: {result['detection_method']}\n"
                f"Decoding: {result['method']}\n"
                f"Detection time: "
                f"{result['detection_ms']:.2f} ms\n"
                f"Decoding time: "
                f"{result['decoding_ms']:.2f} ms\n"
                f"{'-' * 35}\n"
            )

        self.decode_label.setText(
            f"Unique QR results: {len(self.decoded_results)}"
        )


    def copy_results(self):
        """Copy decoded QR information to the clipboard."""

        text = "\n".join(
            result["text"]
            for result in self.decoded_results
        )

        if text:

            QApplication.clipboard().setText(text)

            self.status_label.setText(
                "Status: Results copied"
            )


    def clear_results(self):
        """Clear decoded results and duplicate history."""

        self.decoded_results.clear()
        self.seen_payloads.clear()

        self.result_display.clear()

        self.decode_label.setText(
            "Unique QR results: 0"
        )

        self.last_decode_attempt = 0.0

        self.detection_dirty = True

        self.status_label.setText(
            "Status: Results cleared"
        )


    def draw_qr_detections(self, frame):
        """Draw detected finder patterns and QR boundaries."""

        output = frame.copy()

        for candidate in self.current_candidates:

            cx, cy = candidate["center"]

            cv2.circle(
                output,
                (int(cx), int(cy)),
                5,
                (0, 255, 255),
                -1
            )

        for detection in self.current_detections:

            corners = detection["corners"].astype(
                np.int32
            )

            stale = detection.get("stale", False)

            if stale:
                color = (0, 165, 255)
                label = "QR HELD"
            else:
                color = (0, 255, 0)
                label = "QR DETECTED"

            cv2.polylines(
                output,
                [corners],
                True,
                color,
                3
            )

            x, y = corners[0]

            cv2.putText(
                output,
                label,
                (int(x), max(20, int(y) - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        return output

    
    def get_rectified_preview(self, binary=False):
        """Extract and stabilize the rectified QR preview."""

        fresh_detections = [
            detection
            for detection in self.current_detections
            if not detection.get("stale", False)
        ]

        if fresh_detections:

            detection = min(
                fresh_detections,
                key=lambda item: item.get("score", 0)
            )

            warped = rectify_qr(
                self.current_frame,
                detection["corners"]
            )

            if warped is not None:
                self.last_rectified = warped

        elif not self.current_detections:

            self.last_rectified = None

        if self.last_rectified is None:
            return None

        if binary:
            return prepare_rectified_qr(
                self.last_rectified
            )

        return self.last_rectified


    def refresh_preview(self):

        if self.current_frame is None:
            return

        selected_mode = self.mode_selector.currentText()

        detection_modes = (
            "QR Detection",
            "Perspective Corrected",
            "Rectified Binary"
        )

        if selected_mode in detection_modes:

            self.update_detections()

            if selected_mode == "QR Detection":

                image = self.draw_qr_detections(
                    self.current_frame
                )

            elif selected_mode == "Perspective Corrected":

                image = self.get_rectified_preview()

            else:

                image = self.get_rectified_preview(
                    binary=True
                )

        else:

            # Do not reuse tracking from an earlier frame
            # after switching away from detection mode.
            self.reset_detection()

            self.metrics.detection_times.clear()
            self.metrics.decoding_times.clear()

            self.last_detection_ms = 0.0
            self.last_decoding_ms = 0.0

            stages = process_frame(self.current_frame)
            image = stages[selected_mode]

            self.update_metrics_display()

        if image is None:

            self.image_label.clear()
            self.image_label.setText("No QR code detected")

            return

        self.display_image(image)

    def display_image(self, image):
        """Convert an OpenCV image into a Qt preview."""

        if len(image.shape) == 2:

            image = cv2.cvtColor(
                image,
                cv2.COLOR_GRAY2RGB
            )

        else:

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

        image = np.ascontiguousarray(image)

        height, width, channels = image.shape

        bytes_per_line = image.strides[0]

        qt_image = QImage(
            image.data,
            width,
            height,
            bytes_per_line,
            QImage.Format_RGB888
        ).copy()

        pixmap = QPixmap.fromImage(qt_image)

        self.image_label.setPixmap(
            pixmap.scaled(
                self.image_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )

    def closeEvent(self, event):

        self.stop_camera()
        event.accept()

    
    def capture_frame(self):
        """Save the current original frame."""

        if self.current_frame is None:

            QMessageBox.warning(
                self,
                "Capture Error",
                "No image or camera frame available."
            )

            return

        try:

            path = save_image(
                self.current_frame,
                prefix="capture"
            )

            self.status_label.setText(
                f"Status: Saved {path.name}"
            )

        except (OSError, ValueError, cv2.error) as error:

            QMessageBox.warning(
                self,
                "Capture Error",
                str(error)
            )


    def save_rectified(self):
        """Save a freshly detected, corrected QR image."""

        if self.current_frame is None:

            QMessageBox.warning(
                self,
                "Save Error",
                "No image available."
            )

            return

        # Detect even if the current preview mode
        # is not a detection mode.
        self.update_detections()

        fresh_detections = [
            detection
            for detection in self.current_detections
            if not detection.get("stale", False)
        ]

        if not fresh_detections:

            QMessageBox.warning(
                self,
                "Save Error",
                "No fresh QR detection available."
            )

            return

        detection = min(
            fresh_detections,
            key=lambda item: item.get("score", 0)
        )

        warped = rectify_qr(
            self.current_frame,
            detection["corners"]
        )

        if warped is None:

            QMessageBox.warning(
                self,
                "Save Error",
                "Unable to rectify QR code."
            )

            return

        try:

            prepared = prepare_rectified_qr(warped)

            path = save_image(
                prepared,
                prefix="rectified"
            )

            self.status_label.setText(
                f"Status: Saved {path.name}"
            )

        except (OSError, ValueError, cv2.error) as error:

            QMessageBox.warning(
                self,
                "Save Error",
                str(error)
            )


    def export_history(self):
        """Export the current scan history."""

        if not self.decoded_results:

            QMessageBox.warning(
                self,
                "Export Error",
                "No scan results available."
            )

            return

        try:

            path = export_scan_history(
                self.decoded_results
            )

            self.status_label.setText(
                f"Status: Exported {path.name}"
            )

            QMessageBox.information(
                self,
                "Export Complete",
                f"Scan history saved to:\n{path}"
            )

        except (OSError, ValueError) as error:

            QMessageBox.warning(
                self,
                "Export Error",
                str(error)
            )

