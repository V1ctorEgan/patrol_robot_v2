# ============================================================
# alert.py — Telegram Alert System
# Sends intruder photo + message to your phone instantly
# ============================================================

import os
import datetime
import telegram

from PIL import Image, ImageDraw, ImageFont
import cv2
import numpy as np
from config import (
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
    CAPTURES_DIR,
    ALERT_COOLDOWN_SECONDS
)

# ============================================================
# SECTION 1 — Setup
# ============================================================

# Create captures directory if it doesn't exist
os.makedirs(CAPTURES_DIR, exist_ok=True)

# Track the last time an alert was sent (prevents spam)
_last_alert_time = 0


# ============================================================
# SECTION 2 — Annotate the Intruder Screenshot
# ============================================================

def annotate_intruder_image(frame, face_location):
    """
    Draws a red box around the intruder's face and adds
    a timestamp to the screenshot before sending.

    Args:
        frame: full resolution BGR frame from OpenCV
        face_location: (top, right, bottom, left) tuple

    Returns:
        annotated BGR frame
    """
    annotated = frame.copy()
    top, right, bottom, left = face_location

    # Draw thick red rectangle around face
    cv2.rectangle(annotated, (left, top), (right, bottom), (0, 0, 255), 3)

    # Add "INTRUDER" label above the box
    cv2.rectangle(annotated, (left, top - 35), (right, top), (0, 0, 255), cv2.FILLED)
    cv2.putText(
        annotated,
        "INTRUDER",
        (left + 5, top - 10),
        cv2.FONT_HERSHEY_DUPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # Add timestamp at the bottom of the image
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(
        annotated,
        f"Detected: {timestamp}",
        (10, frame.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2
    )

    return annotated


# ============================================================
# SECTION 3 — Save Screenshot to Disk
# ============================================================

def save_intruder_screenshot(annotated_frame):
    """
    Saves the annotated intruder screenshot to the
    intruder_captures/ folder with a timestamp filename.

    Args:
        annotated_frame: BGR frame with annotations

    Returns:
        filepath: path to the saved image
    """
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"intruder_{timestamp}.jpg"
    filepath = os.path.join(CAPTURES_DIR, filename)

    cv2.imwrite(filepath, annotated_frame)
    print(f"[ALERT] Screenshot saved: {filepath}")

    return filepath


# ============================================================
# SECTION 4 — Send Telegram Alert
# ============================================================

def send_alert(frame, face_location):
    """
    Main alert function called from main.py when an intruder is detected.
    Handles cooldown, annotation, saving, and sending.

    Args:
        frame: full resolution BGR frame
        face_location: (top, right, bottom, left) tuple

    Returns:
        True if alert was sent, False if skipped (cooldown)
    """
    global _last_alert_time
    import time

    current_time = time.time()

    # Check cooldown — don't spam alerts
    time_since_last = current_time - _last_alert_time
    if time_since_last < ALERT_COOLDOWN_SECONDS:
        remaining = int(ALERT_COOLDOWN_SECONDS - time_since_last)
        print(f"[ALERT] Cooldown active — {remaining}s remaining before next alert")
        return False

    # Update last alert time immediately to prevent duplicate sends
    _last_alert_time = current_time

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Annotate the frame with red box + timestamp
    annotated_frame = annotate_intruder_image(frame, face_location)

    # Save screenshot to disk
    filepath = save_intruder_screenshot(annotated_frame)

    # Send via Telegram (synchronous — python-telegram-bot v13)
    print(f"[ALERT] Sending Telegram alert...")
    try:
        bot = telegram.Bot(token=TELEGRAM_BOT_TOKEN)

        # Send text message first
        message = (
            f"SECURITY ALERT!\n\n"
            f"An intruder was detected!\n"
            f"Time: {timestamp}\n"
            f"Photo attached below."
        )
        bot.send_message(
            chat_id=TELEGRAM_CHAT_ID,
            text=message
        )

        # Send the intruder photo
        with open(filepath, "rb") as photo:
            bot.send_photo(
                chat_id=TELEGRAM_CHAT_ID,
                photo=photo,
                caption=f"Intruder detected at {timestamp}"
            )

        print(f"[ALERT] Telegram alert sent successfully!")
        return True

    except Exception as e:
        print(f"[ALERT ERROR] Failed to send Telegram alert: {e}")
        return False