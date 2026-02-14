import numpy
import pandas
import cv2
print(f"Numpy: {numpy.__version__}")
print(f"Pandas: {pandas.__version__}")
print(f"OpenCV: {cv2.__version__}")
try:
    import ultralytics
    print(f"Ultralytics: {ultralytics.__version__}")
except ImportError:
    print("Ultralytics: Not found")
