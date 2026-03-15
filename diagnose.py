import cv2
import os

# List all files in known_faces folder
print("Files in known_faces folder:")
files = os.listdir("known_faces")
for f in files:
    print(f"  - {f}")

if not files:
    print("  EMPTY — no files found!")
else:
    # Test loading the first file found
    filepath = os.path.join("known_faces", files[0])
    print(f"\nTesting: {filepath}")
    
    img = cv2.imread(filepath)
    
    if img is None:
        print("ERROR: OpenCV could not read the file!")
    else:
        print(f"Shape: {img.shape}")
        print(f"dtype: {img.dtype}")
        print(f"min value: {img.min()}")
        print(f"max value: {img.max()}")
        
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        print(f"After RGB conversion shape: {rgb.shape}")
        print(f"After RGB conversion dtype: {rgb.dtype}")
        print(f"Is contiguous: {rgb.flags['C_CONTIGUOUS']}")