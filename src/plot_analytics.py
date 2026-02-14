import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os

def plot_analytics(csv_path, output_dir):
    print(f"Loading data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return

    if df.empty:
        print("Dataframe is empty.")
        return

    os.makedirs(output_dir, exist_ok=True)
    
    # --- Pre-calculate Metrics ---
    # Center points
    df['xc'] = (df['x1'] + df['x2']) / 2
    df['yc'] = (df['y1'] + df['y2']) / 2
    
    # Sort
    df = df.sort_values(["track_id", "frame"])
    
    # Displacement
    df['dx'] = df.groupby("track_id")['xc'].diff().fillna(0)
    df['dy'] = df.groupby("track_id")['yc'].diff().fillna(0)
    df['step_dist'] = np.sqrt(df['dx']**2 + df['dy']**2)
    
    # Speed (smoothed)
    # Simple rolling average of step_dist
    df['speed'] = df.groupby("track_id")['step_dist'].rolling(window=5, min_periods=1).mean().reset_index(0, drop=True)
    
    # Total Distance per ID
    dist_per_id = df.groupby("track_id")['step_dist'].sum().sort_values(ascending=False)
    
    # --- 1. Speed Distribution Histogram ---
    plt.figure(figsize=(10, 6))
    sns.histplot(df['speed'], bins=30, kde=True, color='skyblue')
    plt.title("Player Speed Distribution (Pixel Displacement/Frame)")
    plt.xlabel("Speed (px/frame)")
    plt.ylabel("Frequency")
    plt.grid(True, alpha=0.3)
    out_speed = os.path.join(output_dir, "speed_distribution.png")
    plt.savefig(out_speed)
    plt.close()
    print(f"Saved {out_speed}")
    
    # --- 2. Total Distance Bar Chart ---
    plt.figure(figsize=(12, 6))
    sns.barplot(x=dist_per_id.index, y=dist_per_id.values, palette="viridis", order=dist_per_id.index)
    plt.title("Total Distance Covered by Player ID")
    plt.xlabel("Player ID")
    plt.ylabel("Total Pixels Moved")
    plt.grid(True, axis='y', alpha=0.3)
    out_dist = os.path.join(output_dir, "distance_covered.png")
    plt.savefig(out_dist)
    plt.close()
    print(f"Saved {out_dist}")
    
    # --- 3. Position Heatmap ---
    plt.figure(figsize=(10, 6))
    # Invert Y axis to match image coordinates (0,0 is top-left) rarely works well in plot without inversion
    # But usually for pitch heatmaps we want it top-down. 
    # Standard image coords: Y increases downwards. Plot coords: Y increases upwards.
    # We'll plot Y as negative or invert axis.
    plt.hist2d(df['xc'], df['yc'], bins=[50, 30], cmap='hot_r', cmin=1)
    plt.colorbar(label='Frames Present')
    plt.title("Player Position Heatmap")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.gca().invert_yaxis() # Match image coordinate system (0 at top)
    out_heat = os.path.join(output_dir, "position_heatmap.png")
    plt.savefig(out_heat)
    plt.close()
    print(f"Saved {out_heat}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--output", type=str, default="runs/analytics")
    args = parser.parse_args()
    
    plot_analytics(args.csv, args.output)
