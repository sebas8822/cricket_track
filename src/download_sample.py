import yt_dlp
import os

def download_sample(url, output_path="data/cricket_sample.mp4"):
    print(f"Downloading sample from {url}...")
    ydl_opts = {
        'format': 'best[ext=mp4]',
        'outtmpl': output_path,
        'quiet': False,
        'no_warnings': True,
    }
    
    # Ensure data directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    print(f"Download complete: {output_path}")

if __name__ == "__main__":
    # Updated to a working official highlight clip
    SAMPLE_URL = "https://www.youtube.com/watch?v=6CS_mU8lj3I"
    download_sample(SAMPLE_URL)
