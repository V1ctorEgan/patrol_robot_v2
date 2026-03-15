import dlib
import numpy as np
from PIL import Image

print(f"dlib version: {dlib.__version__}")

# Load image with Pillow
img = Image.open("known_faces/john.jpeg").convert("RGB")
img = img.resize((400, 400))
arr = np.array(img, dtype=np.uint8)

print(f"Array shape: {arr.shape}")
print(f"Array dtype: {arr.dtype}")
print(f"Contiguous: {arr.flags['C_CONTIGUOUS']}")

# Test dlib's HOG detector directly
detector = dlib.get_frontal_face_detector()
print("Detector created OK")

# Try passing array directly
print("Testing direct array detection...")
try:
    dets = detector(arr, 1)
    print(f"SUCCESS! Found {len(dets)} faces")
except Exception as e:
    print(f"Direct array failed: {e}")

# Try via dlib's own image type
print("Testing via dlib array conversion...")
try:
    dlib_img = dlib.array_to_image(arr)
    dets = detector(dlib_img, 1)
    print(f"SUCCESS via dlib conversion! Found {len(dets)} faces")
except Exception as e:
    print(f"dlib conversion failed: {e}")

# Try saving and reloading via dlib
print("Testing via save+reload...")
try:
    img.save("known_faces/test_temp.jpg")
    dlib_img = dlib.load_rgb_image("known_faces/test_temp.jpg")
    dets = detector(dlib_img, 1)
    print(f"SUCCESS via save+reload! Found {len(dets)} faces")
except Exception as e:
    print(f"Save+reload failed: {e}")