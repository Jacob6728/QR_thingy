
import cv2
import numpy as np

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
    QMessageBox
)

from scanner.camera import Camera
from scanner.preprocessing import process_frame
from scanner.qr_detector import detect_qr_codes
from scanner.perspective import (
    rectify_qr,
    prepare_rectified_qr
)
from scanner.tracking import QRTracker


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Custom QR Vision Scanner")
        self.resize(1100, 750)

        self.camera = Camera()
        self.tracker = QRTracker()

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

        self.image_label = QLabel("Camera not started")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(640, 420)

        self.image_label.setStyleSheet(
            "background-color: #202020; color: white;"
        )

        layout.addWidget(self.image_label, stretch=1)

        self.status_label = QLabel("Status: Ready")
        layout.addWidget(self.status_label)

        self.detection_label = QLabel("QR codes detected: 0")
        layout.addWidget(self.detection_label)

    def reset_detection(self):

        self.tracker.reset()

        self.current_detections = []
        self.current_candidates = []
        self.last_rectified = None

        self.detection_dirty = True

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

    def update_detections(self):
        """Run detection once for the current frame."""

        if not self.detection_dirty:
            return

        detections, candidates = detect_qr_codes(
            self.current_frame
        )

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

            stages = process_frame(self.current_frame)
            image = stages[selected_mode]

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
