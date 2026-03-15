# ============================================================
# capture_photo.py
# Takes a photo using your webcam and saves it to known_faces/
# This gives the BEST results because training and detection
# use the same camera in the same environment
# ============================================================
import cv2
import os

name = input("Enter your name (e.g. john): ").strip().lower()
if not name:
    print("No name entered!")
    exit()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("\nCamera open!")
print("Look straight at the camera, make sure your face is well lit")
print("Press SPACE to capture your photo")
print("Press Q to quit without saving\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Show instructions on screen
    cv2.putText(frame, "Look at camera - Press SPACE to capture",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imshow("Capture Training Photo", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):
        # Save the photo
        filename = f"known_faces/{name}.jpg"
        cv2.imwrite(filename, frame)
        print(f"[OK] Photo saved as '{filename}'")
        print("You can now delete the old john.jpeg and use this new photo")
        break
    elif key == ord('q'):
        print("Cancelled.")
        break

cap.release()
cv2.destroyAllWindows()