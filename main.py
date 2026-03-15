# ============================================================
# main.py — Security Patrol Robot
# Main loop that connects all modules together:
#   - face_engine.py  (detection + recognition)
#   - alert.py        (Telegram notifications)
#   - config.py       (all settings)
# ============================================================

import cv2
import time
from face_engine import load_known_faces, process_frame
from alert import send_alert
from config import (
    CAMERA_INDEX,
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
)

# ============================================================
# SECTION 1 — Startup
# ============================================================

def initialize_camera():
    """
    Opens the webcam and sets resolution.
    Returns the VideoCapture object or exits if camera not found.
    """
    print(f"\n[SYSTEM] Opening camera (index {CAMERA_INDEX})...")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    if not cap.isOpened():
        print("[ERROR] Could not open camera!")
        print("        Make sure webcam is connected and not used by another app.")
        exit(1)

    actual_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    print(f"[SYSTEM] Camera opened at {int(actual_w)}x{int(actual_h)}")
    return cap


# ============================================================
# SECTION 2 — FPS Calculator
# ============================================================

class FPSCounter:
    """
    Calculates real-time FPS using a rolling average.
    More accurate than a simple frame counter.
    """
    def __init__(self, avg_over=30):
        self.avg_over = avg_over        # Average over last N frames
        self.timestamps = []            # List of recent frame timestamps

    def update(self):
        now = time.time()
        self.timestamps.append(now)
        # Keep only the last N timestamps
        if len(self.timestamps) > self.avg_over:
            self.timestamps.pop(0)

    def get_fps(self):
        if len(self.timestamps) < 2:
            return 0.0
        # FPS = number of frames / time elapsed
        elapsed = self.timestamps[-1] - self.timestamps[0]
        if elapsed == 0:
            return 0.0
        return (len(self.timestamps) - 1) / elapsed


# ============================================================
# SECTION 3 — Draw System Info on Frame
# ============================================================

def draw_system_info(frame, fps, frame_count, known_count):
    """
    Draws FPS, frame count, and system status on the frame.
    Shows at the top left corner.
    """
    h, w = frame.shape[:2]

    # Semi-transparent dark background for the info panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (280, 80), (0, 0, 0), cv2.FILLED)
    cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

    # FPS counter
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    # Frame counter
    cv2.putText(
        frame,
        f"Frame: {frame_count}",
        (10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )

    # Known faces count
    cv2.putText(
        frame,
        f"Known faces: {known_count}",
        (10, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )

    return frame


# ============================================================
# SECTION 4 — Main Loop
# ============================================================

def main():
    print("\n" + "="*50)
    print("   SECURITY PATROL ROBOT — Starting Up")
    print("="*50)

    # --- Load known faces ---
    print("\n[SYSTEM] Loading known faces...")
    known_encodings, known_names = load_known_faces()

    if not known_encodings:
        print("\n[WARNING] No known faces loaded!")
        print("          Add photos to known_faces/ folder.")
        print("          System will flag ALL faces as intruders.")
    else:
        print(f"[SYSTEM] Loaded {len(known_encodings)} known face(s): {known_names}")

    # --- Initialize camera ---
    cap = initialize_camera()

    # --- Initialize FPS counter ---
    fps_counter = FPSCounter(avg_over=30)

    print("\n[SYSTEM] Security system ACTIVE")
    print("         GREEN box = Known person")
    print("         RED box   = Intruder (alert sent!)")
    print("         Press Q to shut down\n")

    frame_count = 0

    # ============================================================
    # MAIN DETECTION LOOP
    # ============================================================
    while True:

        # --- Read frame from camera ---
        ret, frame = cap.read()

        if not ret:
            print("[ERROR] Failed to grab frame — attempting to reconnect...")
            cap.release()
            time.sleep(1)
            cap = initialize_camera()
            continue

        frame_count += 1
        fps_counter.update()

        # --- Process frame (detect + recognize faces) ---
        annotated_frame, intruder_frames = process_frame(
            frame,
            known_encodings,
            known_names,
            frame_count
        )

        # --- Handle any intruders detected ---
        for intruder_frame, face_location in intruder_frames:
            print(f"\n[SECURITY] INTRUDER DETECTED on frame {frame_count}!")
            send_alert(intruder_frame, face_location)

        # --- Draw system info overlay ---
        fps = fps_counter.get_fps()
        annotated_frame = draw_system_info(
            annotated_frame,
            fps,
            frame_count,
            len(known_encodings)
        )

        # --- Display the frame ---
        cv2.imshow("Security Patrol Robot (Press Q to quit)", annotated_frame)

        # --- Check for quit key ---
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n[SYSTEM] Shutdown requested by user...")
            break

    # ============================================================
    # CLEANUP
    # ============================================================
    cap.release()
    cv2.destroyAllWindows()
    print("[SYSTEM] Camera released.")
    print("[SYSTEM] Security system shut down. Goodbye!")


if __name__ == "__main__":
    main()