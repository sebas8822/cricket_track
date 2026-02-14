import time
import torch
from ultralytics import YOLO
import argparse
import os

def benchmark(model_path, source, device='cuda', frames=300):
    print(f"\n--- Benchmarking: {model_path} ---")
    model = YOLO(model_path)
    
    # Warmup
    print("Warming up...")
    model.track(source=source, device=device, stream=True, verbose=False)
    
    start_time = time.time()
    frame_count = 0
    
    results = model.track(source=source, device=device, stream=True, verbose=False)
    
    for r in results:
        frame_count += 1
        if frame_count >= frames:
            break
            
    end_time = time.time()
    elapsed = end_time - start_time
    fps = frame_count / elapsed
    
    print(f"Processed {frame_count} frames in {elapsed:.2f} seconds.")
    print(f"Average FPS: {fps:.2f}")
    return fps

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="data/cricket_sample.mp4")
    args = parser.parse_args()
    
    if not os.path.exists(args.source):
        print(f"Error: Source {args.source} not found.")
        exit(1)
        
    # 1. Native PyTorch Benchmark
    fps_pt = benchmark("yolo11s.pt", args.source, device='cuda')
    
    # 2. Export to TensorRT (if needed)
    trt_path = "yolo11s.engine"
    if not os.path.exists(trt_path):
        print("\nExporting model to TensorRT...")
        model = YOLO("yolo11s.pt")
        # Note: half=True is usually best for TensorRT on modern GPUs
        model.export(format="engine", device=0, half=True)
        
    # 3. TensorRT Benchmark
    if os.path.exists(trt_path):
        fps_trt = benchmark(trt_path, args.source, device=0)
        improvement = (fps_trt - fps_pt) / fps_pt * 100
        print(f"\nTensorRT Improvement: {improvement:.2f}%")
    else:
        print("\nTensorRT export failed or not supported in this environment.")
