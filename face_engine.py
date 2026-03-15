# ============================================================
# face_engine.py — Face Detection + Recognition Engine
# ============================================================

import cv2
import face_recognition
import numpy as np
import os
import logging
from datetime import datetime
import dlib
from config import (
    KNOWN_FACES_DIR,
    FRAME_SCALE,
    RECOGNITION_TOLERANCE,
    RECOGNITION_FRAME_INTERVAL,
    MIN_FACE_SIZE,
    COLOR_KNOWN,
    COLOR_UNKNOWN,
    COLOR_TEXT,
    FONT_SCALE,
    FONT_THICKNESS,
    LOG_DIR,
    ENABLE_LOGGING,
    WARMUP_FRAMES
)

# ============================================================
# SECTION 1 — Setup Logging
# ============================================================
# Logging records every detection event to a text file
# so you can review what happened even when you weren't watching

if ENABLE_LOGGING:
    os.makedirs(LOG_DIR, exist_ok=True)
    log_filename = os.path.join(
        LOG_DIR,
        f"detections_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s — %(message)s",
        handlers=[
            # logging.FileHandler(log_filename),
            logging.FileHandler(log_filename, encoding='utf-8'),  # Save to file
            logging.StreamHandler()             # Also print to terminal
        ]
    )
    logger = logging.getLogger(__name__)
else:
    logger = logging.getLogger(__name__)
    logger.disabled = True


# ============================================================
# SECTION 2 — Load and Encode Known Faces
# ============================================================
# This runs ONCE at startup — never during the detection loop
# It reads every photo in the known_faces/ folder,
# generates a 128-number face encoding for each,
# and stores them in memory for fast comparison later

def load_known_faces():
    known_encodings = []
    known_names = []

    if not os.path.exists(KNOWN_FACES_DIR):
        logger.warning(f"Known faces directory '{KNOWN_FACES_DIR}' not found!")
        return known_encodings, known_names

    valid_extensions = (".jpg", ".jpeg", ".png")
    image_files = [
        f for f in os.listdir(KNOWN_FACES_DIR)
        if f.lower().endswith(valid_extensions)
    ]

    if not image_files:
        logger.warning(f"No images found in '{KNOWN_FACES_DIR}' folder!")
        return known_encodings, known_names

    logger.info(f"Loading {len(image_files)} known face(s)...")

    for filename in image_files:
        filepath = os.path.join(KNOWN_FACES_DIR, filename)

        # Extract name from filename
        name = os.path.splitext(filename)[0]
        name = name.replace("_", " ").title()

        try:
            # Use Pillow to load image — most reliable on Windows
            from PIL import Image
            pil_image = Image.open(filepath)

            # Convert to RGB (handles RGBA, grayscale, palette modes etc.)
            pil_image = pil_image.convert("RGB")

            # Resize if too large — dlib HOG works best under 800px wide
            max_width = 800
            if pil_image.width > max_width:
                ratio = max_width / pil_image.width
                new_size = (max_width, int(pil_image.height * ratio))
                pil_image = pil_image.resize(new_size, Image.LANCZOS)
                print(f"  Resized to {new_size}")

            # Convert Pillow image → numpy array (RGB, uint8, contiguous)
            image_rgb = np.array(pil_image, dtype=np.uint8)
            image_rgb = np.ascontiguousarray(image_rgb)

            print(f"\nDEBUG '{filename}':")
            print(f"  shape     : {image_rgb.shape}")
            print(f"  dtype     : {image_rgb.dtype}")
            print(f"  contiguous: {image_rgb.flags['C_CONTIGUOUS']}")

        except Exception as e:
            logger.warning(f"Could not open '{filename}': {e} — skipping.")
            continue

        # Detect face locations
        print(f"  Running face detection...")
        face_locations = face_recognition.face_locations(
            image_rgb,
            number_of_times_to_upsample=1,
            model="hog"
        )
        print(f"  Faces found: {len(face_locations)}")

        if not face_locations:
            logger.warning(
                f"No face found in '{filename}' — skipping. "
                f"Make sure the photo is clear and well-lit."
            )
            continue

        # Generate 128-number face encoding
        encodings = face_recognition.face_encodings(
            image_rgb,
            known_face_locations=face_locations
        )

        if not encodings:
            logger.warning(f"Could not encode face in '{filename}' — skipping.")
            continue

        known_encodings.append(encodings[0])
        known_names.append(name)
        logger.info(f"  [OK] Loaded: {name}")

    logger.info(f"Successfully loaded {len(known_encodings)} known face(s).")
    return known_encodings, known_names
# ============================================================
# SECTION 3 — The Main Processing Function
# ============================================================
# This is called every frame from main.py
# It detects faces, recognizes them, and draws results on frame
_last_known_names = {}
def process_frame(frame, known_encodings, known_names, frame_count):
    """
    Processes a single video frame:
    1. Shrinks frame for faster processing
    2. Detects faces using HOG detector
    3. Every Nth frame: recognizes faces using face_recognition
    4. Draws bounding boxes and labels on the original frame
    5. Returns the annotated frame + list of any intruders detected

    Args:
        frame         : raw BGR frame from OpenCV
        known_encodings: list of known face encodings (from load_known_faces)
        known_names   : list of names matching known_encodings
        frame_count   : current frame number (used for frame skipping)

    Returns:
        annotated_frame : frame with boxes and labels drawn on it
        intruder_frames : list of (frame, face_location) for any intruders found
    """
    intruder_frames = []

    # --- Step A: Resize frame for faster AI processing ---
    # We shrink to FRAME_SCALE (25%) for detection and recognition
    # but always DISPLAY the original full-size frame
    small_frame = cv2.resize(frame, (0, 0), fx=FRAME_SCALE, fy=FRAME_SCALE)

    # Convert BGR (OpenCV default) → RGB (what face_recognition needs)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # --- Step B: Detect faces using HOG detector ---
    # face_recognition's built-in HOG detector finds all faces
    # model="hog" = CPU optimized, fast, reliable for frontal faces
    face_locations_small = face_recognition.face_locations(
        rgb_small_frame,
        model="hog"
    )

    # Filter out faces that are too small to identify reliably
    face_locations_small = [
        (top, right, bottom, left)
        for (top, right, bottom, left) in face_locations_small
        if (right - left) >= MIN_FACE_SIZE and (bottom - top) >= MIN_FACE_SIZE
    ]

    # If no valid faces detected, return the frame unchanged
    if not face_locations_small:
        return frame, intruder_frames

    # --- Step C: Scale face locations back to original frame size ---
    # Since we shrunk by FRAME_SCALE (0.25), we multiply by 4 to get
    # coordinates back in the original full-size frame's pixel space
    scale_factor = int(1 / FRAME_SCALE)  # = 4 when FRAME_SCALE = 0.25
    face_locations_full = [
        (
            top    * scale_factor,
            right  * scale_factor,
            bottom * scale_factor,
            left   * scale_factor
        )
        for (top, right, bottom, left) in face_locations_small
    ]

    # --- Step D: Face Recognition (only every Nth frame) ---
    # Detection runs every frame (fast)
    # Recognition runs every RECOGNITION_FRAME_INTERVAL frames (slower)
    face_names = []

    if frame_count % RECOGNITION_FRAME_INTERVAL == 0:

        # Convert full frame to RGB for face_recognition
        rgb_full_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Generate 128-number encodings for each detected face
        # We use the full-size frame + full-size locations for best accuracy
        face_encodings = face_recognition.face_encodings(
            rgb_full_frame,
            face_locations_full
        )

        for i, face_encoding in enumerate(face_encodings):
            name = "INTRUDER"  # Default assumption — must prove identity

            if known_encodings:
                # Compare this face against ALL known face encodings
                # Returns a list of True/False for each known face
                matches = face_recognition.compare_faces(
                    known_encodings,
                    face_encoding,
                    tolerance=RECOGNITION_TOLERANCE
                )

                # Compute Euclidean distance to every known face encoding
                # Lower distance = more similar face = better match
                face_distances = face_recognition.face_distance(
                    known_encodings,
                    face_encoding
                )

                # Find the known face with the smallest distance (best match)
                best_match_index = np.argmin(face_distances)

                if matches[best_match_index]:
                    # It's a known person — use their name
                    name = known_names[best_match_index]

                    # Log recognition with confidence percentage
                    confidence = (1 - face_distances[best_match_index]) * 100
                    logger.info(
                        f"Known face: {name} "
                        f"(confidence: {confidence:.1f}%)"
                    )
                else:
                    # No match found — this is an intruder
                    if frame_count > WARMUP_FRAMES:
                        logger.warning("!!! INTRUDER DETECTED !!!")
                        intruder_frames.append(
                            (frame.copy(), face_locations_full[i])
                        )

            face_names.append(name)
            center = (face_locations_full[i][3] + face_locations_full[i][1]) // 2
            _last_known_names[center] = name

    else:
        # On skipped frames, use last known name so display doesn't blink
        face_names = []
        for i, (top, right, bottom, left) in enumerate(face_locations_full):
            # Use face center position as key to remember last name
            center = (left + right) // 2
            last_name = _last_known_names.get(center, "Detecting...")
            face_names.append(last_name)

    # --- Step E: Draw bounding boxes and labels on the original frame ---
    for (top, right, bottom, left), name in zip(face_locations_full, face_names):

        # Choose box color based on identity
        if name == "INTRUDER":
            color = COLOR_UNKNOWN       # Red  — from config.py
        elif name == "Detecting...":
            color = (255, 165, 0)       # Orange — while processing
        else:
            color = COLOR_KNOWN         # Green — known face

        # Draw rectangle border around the face
        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            color,
            2
        )

        # Draw filled rectangle behind the name label for readability
        cv2.rectangle(
            frame,
            (left, bottom + 5),
            (right, bottom + 30),
            color,
            cv2.FILLED
        )

        # Draw the name text on top of the filled rectangle
        cv2.putText(
            frame,
            name,
            (left + 5, bottom + 22),
            cv2.FONT_HERSHEY_DUPLEX,
            FONT_SCALE,
            COLOR_TEXT,
            FONT_THICKNESS
        )

    return frame, intruder_frames