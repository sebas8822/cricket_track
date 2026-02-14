import pandas as pd
import argparse

def analyze_tracks(csv_path):
    print(f"Analyzing tracking data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    if df.empty:
        print("CSV is empty.")
        return
        
    # 1. Time on Screen (Frames active)
    time_on_screen = df.groupby("track_id").size().rename("frames_active")
    
    # 2. Simple Speed Proxy (Average pixel displacement)
    # x_center = (x1 + x2) / 2, y_center = (y1 + y2) / 2
    df['xc'] = (df['x1'] + df['x2']) / 2
    df['yc'] = (df['y1'] + df['y2']) / 2
    
    # Calculate displacement per track
    df = df.sort_values(["track_id", "frame"])
    df['dx'] = df.groupby("track_id")['xc'].diff().fillna(0)
    df['dy'] = df.groupby("track_id")['yc'].diff().fillna(0)
    df['dist'] = (df['dx']**2 + df['dy']**2)**0.5
    
    avg_speed = df.groupby("track_id")['dist'].mean().rename("avg_px_speed")
    
    # Combine results
    report = pd.concat([time_on_screen, avg_speed], axis=1).reset_index()
    
    print("\n--- Analytics Report ---")
    print(report.to_string(index=False))
    
    report_path = csv_path.replace(".csv", "_analytics.csv")
    report.to_csv(report_path, index=False)
    print(f"\nReport saved to {report_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze tracking CSV for player metrics")
    parser.add_argument("--csv", type=str, required=True, help="Path to tracking CSV")
    
    args = parser.parse_args()
    analyze_tracks(args.csv)
