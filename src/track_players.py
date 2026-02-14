import cv2
import pandas as pd
from ultralytics import YOLO
import argparse
import os

def track_video(model_path, source, tracker_config="botsort.yaml", device="cpu"):
    # Load model
    print(f"Loading model: {model_path} on {device}")
    model = YOLO(model_path)
    
    # Run tracking
    print(f"Starting tracking on {source} using {tracker_config}...")
    results = model.track(
        source=source,
        conf=0.3,
        iou=0.5,
        show=False,
        save=True,
        tracker=tracker_config,
        device=device,
        stream=True
    )
    
    tracking_data = []
    
    for frame_idx, r in enumerate(results):
        if r.boxes.id is not None:
            # Get data for the current frame
            boxes = r.boxes.xyxy.cpu().numpy()
            track_ids = r.boxes.id.int().cpu().tolist()
            confs = r.boxes.conf.cpu().numpy()
            cls = r.boxes.cls.int().cpu().tolist()
            
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box
                tracking_data.append({
                    "frame": frame_idx,
                    "track_id": track_ids[i],
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "confidence": confs[i],
                    "class": cls[i]
                })
                
    # Export to CSV
    if tracking_data:
        df = pd.DataFrame(tracking_data)
        csv_path = source.replace(".mp4", "_tracking.csv")
        df.to_csv(csv_path, index=False)
        print(f"Tracking data exported to {csv_path}")
    else:
        print("No tracks found.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO Multi-Object Tracking with CSV Export")
    parser.add_argument("--model", type=str, default="yolo11s.pt", help="Path to YOLO model")
    parser.add_argument("--source", type=str, required=True, help="Path to video source")
    parser.add_argument("--tracker", type=str, default="botsort.yaml", help="Tracker config (botsort.yaml or bytetrack.yaml)")
    parser.add_argument("--device", type=str, default="cpu", help="Device to run on (cpu or 0 for GPU)")
    
    args = parser.parse_args()
    
    track_video(args.model, args.source, args.tracker, args.device)
