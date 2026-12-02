
# Custom QR Vision Scanner

A desktop computer vision application for detecting,
localizing, rectifying, and decoding QR codes from
static images and live webcam feeds.

Built using Python, OpenCV, NumPy, and PySide6.

Unlike conventional QR scanners that rely entirely
on built-in detection functions, this project
implements a custom QR localization pipeline using
hierarchical contour analysis, geometric finder
pattern grouping, and perspective transformations.

OpenCV's QR decoding functionality is used to
extract the encoded payload after custom localization.

## Features

- Custom QR finder pattern detection
- Hierarchical contour analysis
- Geometric QR localization
- Multiple QR code detection and decoding
- Adaptive and Otsu thresholding
- Multi-scale image processing
- Perspective correction
- QR quiet-zone reconstruction
- Real-time webcam scanning
- Static image scanning
- Temporal detection tracking and smoothing
- Duplicate payload prevention
- Interactive preprocessing visualization
- Real-time performance metrics
- Adjustable scanner settings
- Image capture and rectified QR export
- CSV scan history export
- Automated testing and benchmarking

## Screenshots

### Main Application

![Main Application](docs/screenshots/main_application.png)

### QR Detection For Rotated QR Code

![QR Detection](docs/screenshots/qr_detection.png)

### QR Detection For Skewed QR Code

![Perspective Correction](docs/screenshots/perspective_correction.png)

### Rectified Binary Image Of Previous Code

![Rectified Binary](docs/screenshots/rectified_binary.png)

## Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Application development |
| OpenCV | Computer vision and QR decoding |
| NumPy | Numerical and geometric operations |
| PySide6 | Desktop graphical interface |
| Pytest | Automated testing |
| CSV | Scan history and benchmark exports |

## Computer Vision Pipeline

The application processes images through the
following stages:

1. Image acquisition
2. Grayscale conversion
3. Image thresholding
4. Hierarchical contour extraction
5. Finder pattern validation
6. Geometric finder pattern grouping
7. QR corner estimation
8. Perspective correction
9. QR payload decoding
10. Result visualization and storage

### Pipeline Diagram

```mermaid
flowchart TD
    A[Webcam or Static Image] --> B[Image Preprocessing]
    B --> C[Thresholding]
    C --> D[Contour Extraction]
    D --> E[Finder Pattern Validation]
    E --> F[Geometric Grouping]
    F --> G[QR Corner Estimation]
    G --> H[Perspective Correction]
    G --> I[Direct QR Decoding]
    H --> J[Rectified QR Decoding]
    J --> K[Decoded Payload]
    I --> K
    K --> L[GUI and Scan History]
    G --> M[Temporal Tracking]
    M --> L
```

### Image Preprocessing

Input images are converted to grayscale and processed
using Otsu and adaptive thresholding.

Multiple threshold configurations and image scales
are evaluated to improve detection under different
lighting conditions and image resolutions.

Gaussian blur is also available as a visualization
stage in the graphical interface.

### Finder Pattern Detection

QR codes contain three distinctive finder patterns.

The detector identifies potential finder patterns
using nested contours and evaluates their:

- Quadrilateral geometry
- Aspect ratios
- Contour area ratios
- Concentricity
- Relative dimensions

Candidates are scored and filtered before geometric
grouping.

### Geometric Localization

Candidate finder patterns are grouped into sets
of three using geometric constraints.

The grouping algorithm evaluates:

- Relative distances
- Approximate right-angle geometry
- Finder pattern size consistency
- Candidate confidence scores

The selected finder patterns are used to estimate
the four corners of the QR code.

### Perspective Correction

A perspective transformation maps the estimated
QR quadrilateral onto a square image.

The rectified image can then be converted into a
binary representation and padded with a white
quiet zone to assist decoding.

### QR Decoding

The application uses OpenCV's QR decoder with
the regions produced by the custom detector.

Multiple decoding strategies are attempted:

1. Direct decoding using estimated corners
2. Perspective-corrected decoding
3. Grayscale decoding
4. Binary threshold decoding
5. Binary decoding with an added quiet zone

This separates custom QR localization from the
complexity of implementing the complete QR
encoding and error-correction specification.

### Temporal Tracking

Live webcam detections are stabilized using
temporal retention and corner smoothing.

This reduces visual flickering when detections
are temporarily lost between consecutive frames.

## Installation

### Requirements

- Python 3
- pip
- Webcam (optional)

### Clone the Repository

```bash
git clone <repository-url>
cd <repository-directory>
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Launch the Application

```bash
python main.py
```

## Usage

### Webcam Scanning

1. Launch the application.
2. Start the webcam.
3. Select QR Detection from the preview menu.
4. Position a QR code in front of the camera.
5. View the detected region and decoded payload.

### Static Image Scanning

1. Upload an image containing a QR code.
2. Select QR Detection.
3. Inspect the detected QR boundaries.
4. Select Perspective Corrected or Rectified Binary
   to inspect intermediate processing results.
5. View the decoded information in the results panel.

### Visualization Modes

| Mode | Description |
|------|-------------|
| Original | Unprocessed input image |
| Grayscale | Grayscale conversion |
| Gaussian Blur | Smoothed grayscale image |
| Threshold | Adaptive binary threshold |
| Otsu Threshold | Global automatic threshold |
| QR Detection | Finder patterns and QR boundaries |
| Perspective Corrected | Rectified QR region |
| Rectified Binary | Binary QR with quiet-zone padding |

### Scanner Settings

The graphical interface supports adjustment of:

- Detection retention time
- Corner smoothing
- Decoding interval

Settings can be restored to their default values
through the application.

### Capture and Export

The application supports:

- Saving the current input frame
- Saving a rectified QR image
- Copying decoded results
- Clearing scan history
- Exporting scan history to CSV

Generated captures and scan histories are stored
locally in the captures and data directories.

## Project Structure

```text
QR_thingy/
├── scanner/
│   ├── __init__.py
│   ├── camera.py
│   ├── decoder.py
│   ├── finder_patterns.py
│   ├── metrics.py
│   ├── perspective.py
│   ├── preprocessing.py
│   ├── qr_detector.py
│   ├── storage.py
│   └── tracking.py
├── ui/
│   ├── __init__.py
│   └── main_window.py
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_decoder.py
│   ├── test_detection.py
│   ├── test_metrics.py
│   ├── test_perspective.py
│   ├── test_preprocessing.py
│   └── test_storage.py
├── docs/
│   ├── screenshots/
│   └── benchmarks/
├── captures/
├── data/
├── benchmark.py
├── generate_test_qrs.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Automated Testing

The project includes 51 automated tests covering
six application modules.

| Test Category | Tests |
|---------------|------:|
| Preprocessing | 8 |
| QR Detection | 10 |
| Perspective Correction | 7 |
| QR Decoding | 10 |
| Performance Metrics | 7 |
| Storage and CSV Security | 9 |
| Total | 51 |

All 51 automated tests passed during development.

Run the test suite:

```bash
python -m pytest -v
```

The tests cover expected image transformations,
QR localization, payload correctness, invalid
inputs, performance calculations, file storage,
and CSV formula-injection protection.

## Benchmarking

The scanner was evaluated using 38 synthetic
test images, including:

- Different payload types
- Image rotations
- Perspective distortion
- Low-light conditions
- Uneven lighting
- Gaussian blur
- Random image noise
- Reduced QR image sizes
- Multiple QR codes
- Combined distortions
- Negative images without valid QR codes

Each image was processed five times, producing
190 measured pipeline executions.

Three initial warm-up executions were excluded
from the reported measurements.

### Overall Results

| Metric | Result |
|--------|-------:|
| Test images | 38 |
| Positive images | 35 |
| Negative images | 3 |
| Expected QR payloads | 38 |
| Measured executions | 190 |
| Exact detection count success | 29/35 (82.9%) |
| Exact image decoding success | 29/35 (82.9%) |
| Individual payload recovery | 32/38 (84.2%) |
| Negative detection false positives | 1/3 |
| Negative decoding false positives | 0/3 |

### Results by Category

| Category | Detection | Decoding |
|----------|----------:|---------:|
| Basic QR Codes | 6/6 | 6/6 |
| Rotation | 6/6 | 6/6 |
| Perspective | 2/3 | 2/3 |
| Lighting | 4/4 | 4/4 |
| Blur and Noise | 6/6 | 6/6 |
| Size and Distance | 2/4 | 0/4 |
| Multiple QR Codes | 0/2 | 2/2 |
| Combined Distortions | 3/4 | 3/4 |
| Negative Tests | 2/3 | 3/3 |
| Total | 31/38 | 32/38 |

Detection success is defined as matching the
expected number of QR regions.

Decoding success requires recovering all expected
payloads without producing unexpected payloads.

For negative images, success means producing
no detections or decoded payloads, respectively.

### Key Findings

- Successfully decoded all 22 images across the
  basic, rotation, lighting, and blur/noise
  categories.
- Successfully decoded all six tested rotations.
- Recovered all five expected payloads across
  the two multiple-QR test images.
- Produced no decoded payloads from the three
  negative test images.
- Most ordinary single-code images were processed
  in approximately 7–16 milliseconds.

### Performance Examples

| Test | Average Pipeline Time |
|------|----------------------:|
| Plain Text | 13.70 ms |
| Website URL | 9.49 ms |
| Numeric Payload | 8.60 ms |
| Low Light | 7.43 ms |
| Heavy Blur | 8.17 ms |
| Light Perspective | 7.88 ms |
| Two QR Codes | 141.11 ms |
| Three QR Codes | 350.87 ms |

Pipeline measurements exclude camera acquisition,
GUI rendering, and temporal tracking overhead.

Performance varies depending on hardware,
image resolution, distortion, and the number
of candidate QR regions.

### Reproduce the Benchmark

Generate the synthetic test images:

```bash
python generate_test_qrs.py
```

Run the benchmark:

```bash
python benchmark.py
```

Results are exported to:

```text
data/benchmark_results.csv
```

The development benchmark results are available
in [docs/benchmarks/benchmark_results.csv](
docs/benchmarks/benchmark_results.csv).

## Known Limitations

- Very small QR codes may not contain sufficient
  image detail for reliable localization or decoding.
- Heavy perspective distortion can exceed the
  geometric grouping tolerances.
- Multiple QR codes may produce additional
  localization candidates from incorrect finder
  pattern combinations.
- Additional candidates increase decoding time.
- Finder-pattern-like structures may produce
  localization false positives.
- Extreme combinations of noise, blur, rotation,
  and perspective distortion may prevent detection.
- The benchmark uses synthetic images rather than
  a large annotated real-world dataset.
- Detection accuracy is measured using region
  counts rather than ground-truth polygon overlap.
- Automated tests do not cover GUI interactions
  or physical webcam hardware.

## Future Improvements

Potential extensions include:

- Improved finder pattern association
- Higher-resolution processing for small QR codes
- More robust projective corner estimation
- Alignment pattern detection
- Improved candidate rejection
- Parallel processing of multiple QR regions
- Real-world annotated benchmark datasets
- Automated GUI and tracking tests

## Learning Objectives

This project explores practical applications of:

- Digital image processing
- Computer vision
- Contour hierarchy analysis
- Computational geometry
- Perspective transformations
- Numerical operations
- Real-time image processing
- Desktop application development
- Software testing
- Performance benchmarking
- Modular software architecture

## Acknowledgements

OpenCV provides the underlying image processing,
contour extraction, perspective transformation,
QR encoding, and QR decoding functionality.

PySide6 provides the desktop graphical interface.

The custom localization, candidate validation,
geometric grouping, application integration,
and benchmarking pipeline are implemented within
this project.
