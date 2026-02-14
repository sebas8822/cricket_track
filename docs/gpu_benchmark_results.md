# GPU Benchmark & Tracker Shootout Results
**Date:** 2026-02-01
**Hardware:** NVIDIA GeForce RTX 4070 Laptop GPU
**Environment:** Windows Native (PyTorch 2.5.1+cu121)

## 1. Model Optimization Benchmark
Comparing native PyTorch inference against TensorRT optimized engine (`.engine`).

| Model Format               | Average FPS   | Notes                  |
| :------------------------- | :------------ | :--------------------- |
| **Native PyTorch (fp16)**  | **18.80 FPS** | Baseline performance.  |
| **TensorRT Engine (fp16)** | **19.01 FPS** | **+1.1% Improvement.** |

**Analysis:**
The negligible improvement with TensorRT suggests that the bottleneck is **not** in the YOLO model inference itself (which is extremely fast on this GPU), but likely in the Python-side pre/post-processing or the video I/O pipeline.

---

## 2. Tracker Shootout
Comparing tracking algorithms on the same video source using the native PyTorch model.

| Tracker Algorithm | Average FPS   | Relative Speed | Observations                                                                                                            |
| :---------------- | :------------ | :------------- | :---------------------------------------------------------------------------------------------------------------------- |
| **BoT-SORT**      | 17.00 FPS     | 1.0x           | Significant overhead due to ReID (Re-Identification) deep feature extraction. Better for occlusion recovery but slower. |
| **ByteTrack**     | **30.27 FPS** | **1.78x**      | Purely motion/IoU based. much lighter. Achieves real-time performance (>24 FPS) easily.                                 |

**Conclusion:**
For live sports broadcasting where real-time latency is critical, **ByteTrack** is the recommended choice.
