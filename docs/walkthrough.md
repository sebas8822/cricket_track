# Walkthrough - YOLO Object Tracking for Cricket

## 1. Project Overview
**Objective**: Build a "sports analytics like" system to track cricket players in a broadcast clip.
**Core Tech**: YOLO (v11/v8), ByteTrack (for MOT), OpenCV, Python.

## 2. Execution & Results

### Phase 1: CPU Prototype (Completed)
*   **Setup**: Created strict project structure (`src/`, `data/`, `docs/`).
*   **Tracking**: Successfully ran `src/track_players.py` on `cricket_sample.mp4`.
*   **Output**: Generated `data/cricket_sample_tracking.csv` with `frame, track_id, x1, y1, x2, y2, confidence`.
*   **Analytics**: `src/analytics.py` calculated aggregate stats (frames active, avg speed).

### Phase 2: GPU Optimization & Benchmarking (Completed)
*   **Environment**: Configured CUDA 12.1 for PyTorch on RTX 4070.
*   **Comparison**: 
    *   **Native PyTorch (FP16)**: ~18.8 FPS
    *   **TensorRT (FP16)**: ~19.0 FPS
    *   *Result*: Native PyTorch is sufficient; TensorRT gain was negligible for this model size/batch.

### Phase 3: Tracker Shootout (Completed)
*   **Comparison**: BoT-SORT vs. ByteTrack on GPU.
*   **Results**:
    *   **BoT-SORT**: ~17 FPS
    *   **ByteTrack**: ~30 FPS
*   **Winner**: **ByteTrack** selected for final visualization due to superior real-time performance.

### Phase 4: Visualization & Overlay (Completed)
*   **Script**: `src/visualize_tracking.py`
*   **Feature**: Calculated **smoothed instantaneous speed** (rolling window) for each player.
*   **Overlay**: Drawn Bounding Boxes + ID + Speed (px/fr) on every frame.
*   **Environment Strategy**: Pivoted to **WSL (Windows Subsystem for Linux)** to bypass Windows DLL locking issues with `numpy`/`opencv`.
*   **Output**: `annotated_output.mp4` (2929 frames rendered).

### Phase 5: Analytics Visualization (Completed)
*   **Script**: `src/plot_analytics.py`
*   **Visualizations**: generated static charts to augment the video overlay.
    *   **Speed Distribution**: Shows the spread of player speeds (idle vs running).
    *   **Distance Covered**: Identifies the most active players by total pixel displacement.
    *   **Position Heatmap**: Visualizes field coverage (note: "top-down" view is from camera perspective).

**Generated Charts:**

![Speed Distribution](file:///d:/My%20Drive/10.%20Professional%20Projects/2026-Projects/yolo_objectT/runs/analytics/speed_distribution.png)
![Distance Covered](file:///d:/My%20Drive/10.%20Professional%20Projects/2026-Projects/yolo_objectT/runs/analytics/distance_covered.png)
![Position Heatmap](file:///d:/My%20Drive/10.%20Professional%20Projects/2026-Projects/yolo_objectT/runs/analytics/position_heatmap.png)


## 3. Key Findings
*   **WSL Stability**: The user correctly identified that WSL is far more stable for this Python/computer-vision stack than native Windows, avoiding critical file locking errors.
*   **ByteTrack Speed**: Essential for achieving real-time (30fps) processing for visualization.
*   **Smoothed Speed**: Raw frame-to-frame displacement is noisy; a 5-frame rolling average provides a professional "speedometer" look.
