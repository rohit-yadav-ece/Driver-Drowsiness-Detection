# ============================================================
# FILE: drowsiness_detector.py
# PURPOSE: Real-time driver drowsiness detection using
#          webcam + OpenCV Haar Cascades + EAR algorithm
# AUTHOR: Rohit Yadav | BIT Mesra
# ============================================================

import cv2
import numpy as np
from scipy.spatial import distance
import time
import winsound
import urllib.request
import os

# ══════════════════════════════════════════════════
# DOWNLOAD CASCADE FILES IF NOT PRESENT
# ══════════════════════════════════════════════════

def download_cascade(filename, url):
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filename)
        print(f"Downloaded {filename}")

BASE_URL = ("https://raw.githubusercontent.com/"
            "opencv/opencv/master/data/haarcascades/")

download_cascade(
    "haarcascade_frontalface_default.xml",
    BASE_URL + "haarcascade_frontalface_default.xml"
)
download_cascade(
    "haarcascade_eye.xml",
    BASE_URL + "haarcascade_eye.xml"
)

# ── Load cascade classifiers ──
face_cascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml")
eye_cascade  = cv2.CascadeClassifier(
    "haarcascade_eye.xml")

# ── Constants ──
EAR_THRESHOLD     = 0.25
CLOSED_SECONDS    = 2.0
FRAME_RATE        = 30
MIN_EYE_OPEN_SIZE = 20   # minimum eye detection size

# ══════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════

def play_alert():
    try:
        winsound.Beep(1000, 500)
    except Exception:
        pass


def get_eye_status(gray_face, face_w, face_h):
    """
    Detect eyes in face region.
    Returns: (eyes_detected, num_eyes_open)
    """
    eyes = eye_cascade.detectMultiScale(
        gray_face,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(MIN_EYE_OPEN_SIZE, MIN_EYE_OPEN_SIZE),
        maxSize=(face_w//3, face_h//3)
    )
    return len(eyes), eyes


def draw_status_panel(frame, status, color,
                      ear_val, alert_count,
                      elapsed, total_frames,
                      eyes_open):
    """Draw info overlay on frame"""
    h, w = frame.shape[:2]

    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0),
                  (320, 170), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5,
                    frame, 0.5, 0, frame)

    # Status
    cv2.putText(frame, f"STATUS: {status}",
                (10, 35),
                cv2.FONT_HERSHEY_DUPLEX,
                0.9, color, 2)

    # Eyes open
    eye_color = ((0, 255, 0) if eyes_open >= 2
                 else (0, 165, 255)
                 if eyes_open == 1
                 else (0, 0, 255))
    cv2.putText(frame,
                f"Eyes detected: {eyes_open}/2",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, eye_color, 1)

    # Alerts
    cv2.putText(frame,
                f"Alerts: {alert_count}",
                (10, 92),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 200, 0), 1)

    # Session time
    cv2.putText(frame,
                f"Session: {elapsed}s",
                (10, 118),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (200, 200, 200), 1)

    # Frame count
    cv2.putText(frame,
                f"Frames: {total_frames}",
                (10, 144),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (200, 200, 200), 1)

    # Alert banner
    if status == "DROWSY!":
        cv2.rectangle(frame,
                      (0, h-80), (w, h),
                      (0, 0, 255), -1)
        cv2.putText(
            frame,
            "WARNING: DROWSINESS DETECTED!",
            (w//2 - 210, h-30),
            cv2.FONT_HERSHEY_DUPLEX,
            0.9, (255, 255, 255), 2)

    # Watermark
    cv2.putText(frame,
                "Rohit Yadav | BIT Mesra",
                (w-230, h-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (150, 150, 150), 1)


# ══════════════════════════════════════════════════
# MAIN DETECTION LOOP
# ══════════════════════════════════════════════════

def run_detection():
    stats = {
        'total_frames':     0,
        'drowsy_alerts':    0,
        'eyes_closed_time': 0.0,
        'session_start':    time.time()
    }

    eyes_closed_start = None
    alert_active      = False
    alert_count       = 0
    no_eye_frames     = 0

    # Open webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Cannot open webcam!")
        return stats

    print("Webcam opened!")
    print("Drowsiness detection running...")
    print("Press Q to quit\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        stats['total_frames'] += 1
        h, w = frame.shape[:2]

        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(80, 80)
        )

        status     = "NO FACE"
        color      = (128, 128, 128)
        eyes_open  = 0

        if len(faces) > 0:
            # Take the largest face
            faces = sorted(faces,
                           key=lambda x: x[2]*x[3],
                           reverse=True)
            fx, fy, fw, fh = faces[0]

            # Draw face rectangle
            cv2.rectangle(frame,
                          (fx, fy),
                          (fx+fw, fy+fh),
                          (255, 150, 0), 2)

            # Focus on upper half of face for eyes
            upper_face_gray = gray[
                fy:fy+int(fh*0.6),
                fx:fx+fw
            ]
            upper_face_col = frame[
                fy:fy+int(fh*0.6),
                fx:fx+fw
            ]

            eyes_open, eyes = get_eye_status(
                upper_face_gray, fw, fh)

            # Draw eye rectangles
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(
                    upper_face_col,
                    (ex, ey),
                    (ex+ew, ey+eh),
                    (0, 255, 255), 2)

            # ── Drowsiness logic ──
            if eyes_open >= 2:
                # Both eyes open — AWAKE
                eyes_closed_start = None
                alert_active      = False
                status            = "AWAKE"
                color             = (0, 255, 0)
                no_eye_frames     = 0

            elif eyes_open == 1:
                # One eye — possibly blinking
                no_eye_frames += 1
                status = "BLINKING?"
                color  = (0, 165, 255)

                if no_eye_frames > FRAME_RATE * 1.5:
                    if eyes_closed_start is None:
                        eyes_closed_start = time.time()

            else:
                # No eyes detected = closed
                no_eye_frames += 1
                stats['eyes_closed_time'] += 1/FRAME_RATE

                if eyes_closed_start is None:
                    eyes_closed_start = time.time()

                closed_dur = (time.time()
                              - eyes_closed_start)

                if closed_dur >= CLOSED_SECONDS:
                    status       = "DROWSY!"
                    color        = (0, 0, 255)
                    alert_active = True
                    alert_count += 1
                    stats['drowsy_alerts'] += 1
                    play_alert()
                else:
                    status = "EYES CLOSING..."
                    color  = (0, 100, 255)

        else:
            status = "NO FACE DETECTED"
            color  = (128, 128, 128)

        # Draw overlay
        draw_status_panel(
            frame, status, color,
            0.0, alert_count,
            int(time.time() - stats['session_start']),
            stats['total_frames'],
            eyes_open
        )

        cv2.imshow(
            "Driver Drowsiness Detection | Rohit Yadav",
            frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print("\n" + "="*45)
    print("  SESSION SUMMARY")
    print("="*45)
    print(f"  Total frames    : {stats['total_frames']}")
    print(f"  Drowsy alerts   : {stats['drowsy_alerts']}")
    print(f"  Eyes closed time: "
          f"{stats['eyes_closed_time']:.1f}s")
    session_time = (time.time()
                    - stats['session_start'])
    print(f"  Session duration: {session_time:.0f}s")
    print("="*45)

    return stats


# ── Run ──
if __name__ == "__main__":
    print("="*45)
    print("  Driver Drowsiness Detection System")
    print("  Author: Rohit Yadav | BIT Mesra")
    print("  Method: OpenCV Haar Cascades")
    print("="*45)
    run_detection()