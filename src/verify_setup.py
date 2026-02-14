import sys
import torch
import cv2
import ultralytics

def verify():
    print(f"Python version: {sys.version}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"OpenCV version: {cv2.__version__}")
    print(f"Ultralytics version: {ultralytics.__version__}")
    
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")
    if cuda_available:
        print(f"GPU device: {torch.cuda.get_device_name(0)}")
        print(f"Memory allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")

if __name__ == "__main__":
    print("--- Environment Verification ---")
    try:
        verify()
        print("--- Setup verified successfully! ---")
    except Exception as e:
        print(f"Setup verification failed: {e}")
        sys.exit(1)
