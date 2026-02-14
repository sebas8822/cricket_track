import time
from ultralytics import YOLO
import argparse
import os

def run_tracker_benchmark(model_path, source, tracker_type, device='cuda'):
    print(f"\n--- Testing Tracker: {tracker_type} ---")
    model = YOLO(model_path)
    
    # Warmup
    model.track(source=source, tracker=tracker_type, device=device, stream=True, verbose=False)
    
    start_time = time.time()
    frame_count = 0
    
    # Only benchmark the first 500 frames for speed
    results = model.track(source=source, tracker=tracker_type, device=device, stream=True, verbose=False)
    
    for r in results:
        frame_count += 1
        if frame_count >= 500:
            break
            
    end_time = time.time()
    elapsed = end_time - start_time
    fps = frame_count / elapsed
    
    print(f"[{tracker_type}] Processed {frame_count} frames in {elapsed:.2f} seconds.")
    print(f"[{tracker_type}] Average FPS: {fps:.2f}")
    return fps

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="data/cricket_sample.mp4")
    args = parser.parse_args()
    
    if not os.path.exists(args.source):
        print(f"Error: Source {args.source} not found.")
        exit(1)
        
    model_pt = "yolo11s.pt"
    
    # Run Shootout
    fps_botsort = run_tracker_benchmark(model_pt, args.source, "botsort.yaml")
    fps_bytetrack = run_tracker_benchmark(model_pt, args.source, "bytetrack.yaml")
    
    print("\n--- Tracker Shootout Summary ---")
    print(f"BoT-SORT:  {fps_botsort:.2f} FPS")
    print(f"ByteTrack: {fps_bytetrack:.2f} FPS")
    
    if fps_bytetrack > fps_botsort:
        diff = (fps_bytetrack - fps_botsort) / fps_botsort * 100
        print(f"ByteTrack is {diff:.2f}% faster than BoT-SORT.")
    else:
        diff = (fps_botsort - fps_bytetrack) / fps_bytetrack * 100
        print(f"BoT-SORT is {diff:.2f}% faster than ByteTrack (unexpected).")
