# Real-Time Multi-Object Tracker

A C++ implementation of the SORT (Simple Online and Realtime Tracking) algorithm — real-time detection and persistent tracking of multiple objects across video frames.

Built with YOLOv8 detection, Kalman filter state estimation, and the Hungarian algorithm for optimal track-detection assignment. Designed for performance-critical environments.

---

## Demo

> Demo video coming — currently in active development.

---

## What it does

Given a video feed, the tracker:
- Detects all objects in each frame using YOLOv8 (via ONNX Runtime)
- Assigns each object a persistent ID that survives across frames
- Predicts where each object will be next frame using a Kalman filter
- Re-identifies objects after brief occlusion without changing their ID
- Draws trajectory trails and velocity vectors for each active track

---

## Architecture

```
VideoCapture
     │
     ▼
  Detector          YOLOv8 via ONNX Runtime
  (per frame)       Preprocessing → Inference → NMS
     │
     ▼  vector<Detection>
  Tracker::update()
     │
     ├── predict()  all existing KalmanTracks forward one frame
     │
     ├── buildCostMatrix()   1 - IoU(predicted_box, detection)
     │
     ├── hungarianAssign()   optimal assignment in O(n³)
     │
     ├── update matched tracks
     ├── coast unmatched tracks (Kalman keeps predicting)
     └── create new tracks from unmatched detections
     │
     ▼  vector<KalmanTrack>  (confirmed only)
  Visualization
  (bounding boxes, IDs, trajectory trails, HUD)
```

---

## Kalman Filter State

Each track maintains an 8-dimensional state vector:

```
x = [cx, cy, s, r, dcx, dcy, ds, dr]

cx, cy  — bounding box center (pixels)
s       — box area (scale)
r       — aspect ratio width/height (treated as constant)
dcx     — velocity in x
dcy     — velocity in y
ds      — rate of change of scale
dr      — rate of change of aspect ratio (effectively 0)
```

On `predict()`: constant velocity model advances the state one frame.  
On `update()`: Kalman gain correction incorporates the new detection.

---

## Project structure

```
mot-tracker/
├── include/
│   ├── Detection.h       # Detection struct, IoU
│   ├── Detector.h        # YOLOv8 ONNX wrapper
│   ├── KalmanTrack.h     # Single object tracker
│   ├── Hungarian.h       # Assignment algorithm
│   └── Tracker.h         # Multi-object orchestrator
├── src/
│   ├── Detection.cpp
│   ├── Detector.cpp
│   ├── KalmanTrack.cpp
│   ├── Hungarian.cpp
│   ├── Tracker.cpp
│   └── main.cpp
├── tests/
│   └── test_all.cpp      # Catch2 unit tests
├── scripts/
│   ├── export_yolo.py    # Export YOLOv8 to ONNX
│   └── evaluate.py       # MOTA/IDF1 evaluation
├── models/               # Place .onnx model here (gitignored)
├── data/                 # Test videos (gitignored)
└── CMakeLists.txt
```

---

## Dependencies

| Dependency | Version | Purpose |
|---|---|---|
| OpenCV | >= 4.5 | Video I/O, image processing |
| Eigen3 | >= 3.4 | Kalman filter matrix math |
| ONNX Runtime | >= 1.16 | YOLOv8 inference |
| Catch2 | >= 3.0 | Unit tests (optional) |

---

## Build

```bash
# Install dependencies (Ubuntu/Debian)
sudo apt install cmake libopencv-dev libeigen3-dev

# Install ONNX Runtime
# Download from https://github.com/microsoft/onnxruntime/releases
# Extract to /usr/local or pass -DONNXRUNTIME_ROOT=<path> to cmake

# Build
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

# Build with tests
cmake .. -DBUILD_TESTS=ON
make -j$(nproc)
ctest
```

---

## Export YOLOv8 model

```bash
pip install ultralytics
python scripts/export_yolo.py --model yolov8n --output models/yolov8n.onnx
```

Supported variants: `yolov8n` (fastest), `yolov8s`, `yolov8m` (most accurate).

---

## Run

```bash
# On a video file
./build/mot_tracker models/yolov8n.onnx data/test.mp4

# On a webcam (device 0)
./build/mot_tracker models/yolov8n.onnx 0

# Press 'q' to quit
```

---

## Evaluate on MOT17

```bash
# Download MOT17 from https://motchallenge.net
# Run tracker and save output in MOT format (implement --save flag — WIP)

pip install motmetrics
python scripts/evaluate.py --gt data/mot17/gt.txt --pred results/pred.txt
```

Target benchmark: within 5% of published SORT results on MOT17 (MOTA ~33%).

---

## Tracker configuration

Tunable parameters in `TrackerConfig`:

```cpp
TrackerConfig config;
config.maxAge    = 3;     // frames to keep a lost track alive (coast)
config.minHits   = 2;     // detections before a track is confirmed
config.iouThresh = 0.30f; // minimum IoU to allow a track-detection match
```

Lower `iouThresh` = more aggressive matching (risk of wrong assignments).  
Higher `maxAge` = tracks survive longer occlusions (risk of ghost tracks).

---

## Roadmap

- [ ] Threaded pipeline (detection + tracking on separate threads)
- [ ] MOTA/IDF1 benchmark numbers on MOT17
- [ ] Mahalanobis distance gating (replaces hard IoU threshold)
- [ ] Appearance embeddings (DeepSORT extension)
- [ ] Alert zones with JSON event stream output
- [ ] GitHub Actions CI

---

## Background

SORT (Bewley et al., 2016) is the foundational online multi-object tracking algorithm. It combines:
- A Kalman filter for state estimation under motion uncertainty
- The Hungarian algorithm for optimal assignment between predicted tracks and new detections

This implementation is written from scratch in modern C++17 as a systems programming exercise, with no reference to existing C++ SORT implementations. The Python reference (github.com/abewley/sort) was used only to validate algorithmic correctness.

---

## References

- [SORT paper — Bewley et al. 2016](https://arxiv.org/abs/1602.00763)
- [Welch & Bishop — Introduction to the Kalman Filter](https://www.cs.unc.edu/~welch/kalman/)
- [MOT Challenge benchmark](https://motchallenge.net)
- [YOLOv8 — Ultralytics](https://docs.ultralytics.com)
