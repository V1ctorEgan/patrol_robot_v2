# ============================================================
# test_alert.py — Tests the Telegram alert system
# independently before integrating with the full system
# ============================================================

import cv2
from alert import send_alert

print("Testing Telegram alert system...")
print("This will send a real message to your Telegram!")

# Create a fake intruder frame (black image with red text)
test_frame = cv2.imread("known_faces/egan.jpg")

if test_frame is None:
    # If no image found, create a blank test frame
    import numpy as np
    test_frame = np.zeros((480, 640, 3), dtype="uint8")
    cv2.putText(
        test_frame,
        "TEST INTRUDER FRAME",
        (100, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

# Fake face location in center of frame
fake_face_location = (100, 400, 350, 150)

print("Sending test alert to your Telegram...")
result = send_alert(test_frame, fake_face_location)

if result:
    print("[OK] Alert sent! Check your Telegram now.")
else:
    print("[FAILED] Alert was not sent — check your token and chat ID.")