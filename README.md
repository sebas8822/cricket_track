# 🏏 YOLO Cricket Analytics - Player Tracking & Metrics

![YOLOv11](https://img.shields.io/badge/YOLO-v11-blue) ![Tracking](https://img.shields.io/badge/MOT-BoT--SORT-green) ![Python](https://img.shields.io/badge/Python-3.10%2B-blue)

A professional-grade computer vision pipeline for **cricket player tracking** and **performance analytics**. This project leverages state-of-the-art **YOLOv11** object detection and **BoT-SORT/ByteTrack** multi-object tracking (MOT) to analyze broadcast footage, generating actionable insights like player speed, time-on-screen, and heatmaps.

---

## 🏆 Key Achievements

This repository demonstrates a complete end-to-end video analytics pipeline:

*   **Advanced Object Tracking**:
    *   Implemented **YOLOv11s** + **BoT-SORT** for robust player tracking, handling occlusions and camera pans effectively.
    *   Achieved stable ID retention across broadcast cuts (confirmed in [processing logs](docs/processing_log.md)).
*   **Performance Metrics Extraction**:
    *   Calculates **Real-time Player Speed** (px/sec) and **Time-on-Screen**.
    *   Exports frame-by-frame analytical data to CSV for downstream visualization (Tableau/PowerBI).
*   **Dual-Environment Engineering**:
    *   Seamlessly runs on **Windows (PowerShell)** and **Linux (WSL2)** using a unified `uv` dependency workflow.
    *   Optimized for both **CPU** (demo compatibility) and **GPU** (high-performance inference).

> 📄 **See tracking results & logs:** [docs/processing_log.md](docs/processing_log.md)

---

## 🔮 Roadmap & Future Expansions

We are actively expanding this project to include professional sports analytics features:

- [ ] **TensorRT Optimization**: Export YOLO models to TensorRT engines for <10ms inference latency.
- [ ] **Comparative Analysis**: A/B testing **BoT-SORT vs. ByteTrack** to optimize for ID switching in crowded scenes.
- [ ] **Tactical Heatmaps**: Generating 2D top-down view mappings of player positions (fielding charts).
- [ ] **Web Dashboard**: A React/Next.js frontend to visualize the tracking data interactively.

---

## 🏗️ Project Structure
- `docs/`: Documentation, research notes, and processing logs.
- `src/`: Source code for tracking, analytics, and verification.
- `data/`: (Ignored via .gitignore) Local storage for video inputs and dataset outputs.
- `scripts/`: Cross-platform setup and maintenance scripts.

---

## 🔧 Setup & Environment

This project uses **[uv](https://github.com/astral-sh/uv)** for lightning-fast, reproducible dependency management.

### Prerequisites
- **uv** installed (`pip install uv` or via script).
- Python 3.10+.
- *Optional:* NVIDIA GPU with CUDA for real-time performance.

### 🪟 Windows Setup
1. Open PowerShell in the project root.
2. Initialize environment:
   ```powershell
   .\scripts\setup_env.ps1
   ```
3. Verify installation:
   ```powershell
   uv run src\verify_setup.py
   ```

### 🐧 Linux (WSL2) Setup
1. Open terminal in project root.
2. Initialize environment:
   ```bash
   chmod +x scripts/setup_env.sh
   ./scripts/setup_env.sh
   ```
3. Verify installation:
   ```bash
   uv run src/verify_setup.py
   ```

---

## 📦 Dependencies
Managed strictly via `pyproject.toml`. Key libraries include:
- `ultralytics`: Core YOLO tracking & detection.
- `opencv-python`: Video I/O and frame processing.
- `pandas`: Data analysis and CSV export.
- `torch`: Deep learning backend.

---

## 🚀 Usage Guide

The pipeline is modular: **Download -> Track -> Analyze**.

### 1. Download Sample Data
Fetch a sample cricket highlight clip (YouTube):
```bash
uv run src/download_sample.py
```

### 2. Run Tracking Pipeline
Execute the tracker (CPU/GPU auto-detected, defaults to CPU for broad compatibility):
```bash
uv run src/track_players.py --source data/cricket_sample.mp4 --conf 0.25
```
*   **Output**: Annotated video in `runs/detect/track/` and data in `data/tracking_results.csv`.

### 3. Generate Analytics Report
Compute speed and engagement metrics from the tracking data:
```bash
uv run src/analytics.py --csv data/tracking_results.csv
```
*   **Output**: Console summary of top players by speed and duration.

---

## 🤝 Contributing
1. Fork the repo.
2. Use `uv sync` to install dev dependencies.
3. Submit a PR with a description of changes.

---
*Created by [Your Name] for the 2026 Professional Portfolio.*
