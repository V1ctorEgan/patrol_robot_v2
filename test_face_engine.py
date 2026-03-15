
import cv2
from face_engine import load_known_faces, process_frame
from config import CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT

def main():
    # --- Step 1: Load known faces from known_faces/ folder ---
    print("\n Loading known faces...")
    known_encodings, known_names = load_known_faces()

    if not known_encodings:
        print("\n⚠️  No known faces loaded!")
        print("    Please add at least one photo to the known_faces/ folder.")
        print("    Example: known_faces/joe.jpg")
        return

    print(f"\n✓ Loaded {len(known_encodings)} known face(s): {known_names}")

    # --- Step 2: Open webcam ---
    print(f"\n Opening camera (index {CAMERA_INDEX})...")
    cap = cv2.VideoCapture(CAMERA_INDEX)

    # Set camera resolution from config
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    if not cap.isOpened():
        print("❌ Could not open camera!")
        print("   Make sure your webcam is connected and not used by another app.")
        return

    print("✓ Camera opened successfully!")
    print("\n🎥 Starting live detection...")
    print("   GREEN box = Known face (you!)")
    print("   RED box   = Intruder (unknown face)")
    print("   Press 'Q' to quit\n")

    frame_count = 0

    while True:
        # --- Step 3: Read a frame from the webcam ---
        ret, frame = cap.read()

        if not ret:
            print("❌ Failed to grab frame from camera!")
            break

        frame_count += 1

        # --- Step 4: Process the frame ---
        # This runs detection + recognition and draws boxes
        annotated_frame, intruder_frames = process_frame(
            frame,
            known_encodings,
            known_names,
            frame_count
        )

        # --- Step 5: Show FPS on screen ---
        # Simple FPS counter to monitor performance
        cv2.putText(
            annotated_frame,
            f"Frame: {frame_count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        # --- Step 6: Display the frame ---
        cv2.imshow("Security Robot - Face Test (Press Q to quit)", annotated_frame)

        # --- Step 7: Check for intruders ---
        if intruder_frames:
            print(f"🚨 INTRUDER DETECTED on frame {frame_count}!")

        # --- Step 8: Quit on 'Q' key press ---
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n Shutting down...")
            break

    # --- Cleanup ---
    cap.release()
    cv2.destroyAllWindows()
    print("✓ Camera released. Test complete!")


if __name__ == "__main__":
    main()