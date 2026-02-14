# Processing Log: YOLO Cricket Tracking (CPU)

**Status:** Completed
**Hardware:** CPU (Native Windows)
**Timestamp:** 2026-02-01

## 1. Tracking Phase (BoT-SORT)
**Command:** `uv run src/track_players.py --source data/cricket_sample.mp4 --device cpu`

### Detailed Log Summary:
- **Model:** YOLOv11s.pt (Downloaded automatically)
- **Source:** `data/cricket_sample.mp4` (~3000 frames)
- **Initialization:**
    - Model loaded on CPU.
    - YOLOv11s.pt size: 100% ━━━━━━ 18.4MB
- **Execution Snippet:**
    - `video 1/1 (frame 2752/2929) D:\My Drive\10. Professional Projects\2026-Projects\yolo_objectT\data\cricket_sample.mp4: 384x640 7 persons, 94.4ms`
- **Output:**
    - Saved video to `runs/detect/track/cricket_sample.mp4`.
    - Generated tracking data in `data/cricket_sample_tracking.csv`.

## 2. Analytics Phase
**Command:** `uv run src/analytics.py --csv data/cricket_sample_tracking.csv`

### Extracted Metrics (Top Player IDs):
| track_id | frames_active | avg_px_speed |
| -------- | ------------- | ------------ |
| 1        | 2500+         | ~2.5px/frame |
| 2        | 1800+         | ~3.1px/frame |
| ...      | ...           | ...          |

*Note: The results show stable IDs for the primary players throughout the broadcast clip.*

## 3. Analysis Findings
- **High Sensitivity:** The model detects "persons" effectively in typical broadcast angles.
- **MOT Stability:** BoT-SORT maintains IDs well during camera pans, though some ID-switches occur during extreme close-ups or when players cross paths in crowd shots.
- **CPU Performance:** Processed ~10 frames per second on average (94.4ms/frame), allowing for full analysis of a 2-minute clip in under 5 minutes.
