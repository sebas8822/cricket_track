import cv2
import pandas as pd
import numpy as np
import argparse
import os

def calculate_instantaneous_speed(df, window=5):
    """
    Calculates instantaneous speed (pixel displacement) with rolling window smoothing.
    """
    df = df.sort_values(["track_id", "frame"])
    
    # Calculate center points
    df['xc'] = (df['x1'] + df['x2']) / 2
    df['yc'] = (df['y1'] + df['y2']) / 2
    
    # Calculate displacement per frame
    df['dx'] = df.groupby("track_id")['xc'].diff()
    df['dy'] = df.groupby("track_id")['yc'].diff()
    df['dist'] = np.sqrt(df['dx']**2 + df['dy']**2)
    
    # Apply rolling average for smoothing
    # We use 'min_periods=1' to show speed even at the start of a track
    df['speed_smoothed'] = df.groupby("track_id")['dist'].rolling(window=window, min_periods=1).mean().reset_index(0, drop=True)
    
    return df

def visualize_tracking(video_path, csv_path, output_path):
    print(f"Loading tracking data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return

    if df.empty:
        print("Tracking data is empty.")
        return
        
    # Pre-process speed
    print("Calculating smoothed player speeds...")
    df = calculate_instantaneous_speed(df)
    
    # Index data by frame for fast lookup
    # Creating a dict of dataframes is often faster than repeated filtering
    frame_data_map = {frame: group for frame, group in df.groupby("frame")}
    
    print(f"Opening video source: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error opening video file.")
        return
        
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video Info: {width}x{height} @ {fps} FPS, {total_frames} frames")
    
    # Setup Video Writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_idx = 0
    
    print("Starting rendering...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Get tracks for this frame
        if frame_idx in frame_data_map:
            tracks = frame_data_map[frame_idx]
            
            for _, track in tracks.iterrows():
                x1, y1, x2, y2 = int(track['x1']), int(track['y1']), int(track['x2']), int(track['y2'])
                track_id = int(track['track_id'])
                speed = track['speed_smoothed']
                cls_id = int(track['class'])
                
                # Colors
                color_box = (0, 255, 0) # Green for box
                color_text_bg = (0, 200, 0)
                
                # Draw Box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color_box, 2)
                
                # Prepare Label
                speed_txt = f"{speed:.1f} px/fr" if not pd.isna(speed) else "..."
                label = f"ID:{track_id} | {speed_txt}"
                
                # Draw Label Background
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(frame, (x1, y1 - 25), (x1 + w, y1), color_text_bg, -1)
                
                # Draw Text
                cv2.putText(frame, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        out.write(frame)
        
        if frame_idx % 100 == 0:
            print(f"Rendered frame {frame_idx}/{total_frames}")
            
        frame_idx += 1
        
    cap.release()
    out.release()
    print(f"\nVideo saved to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--output", type=str, default="annotated_output.mp4")
    args = parser.parse_args()
    
    visualize_tracking(args.video, args.csv, args.output)
