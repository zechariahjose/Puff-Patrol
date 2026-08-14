"""
PUFF PATROL
-----------
Watches your webcam feed, tracks your face and hands with MediaPipe's
Tasks API, and sounds the alarm whenever a hand lingers near your mouth
for too long.

Run:
    python puff_patrol.py

Quit:
    press 'q' with the video window focused

Tune it with flags, e.g.:
    python puff_patrol.py --sensitivity 1.3 --cooldown 8 --mute

First run will auto-download two small MediaPipe model files (a few MB
total) into a "models" folder next to this script.
"""

import argparse
import json
import os
import random
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

try:
    import sounddevice as sd
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STATS_FILE = os.path.join(SCRIPT_DIR, "puff_patrol_stats.json")
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")

FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
FACE_MODEL_PATH = os.path.join(MODELS_DIR, "face_landmarker.task")
HAND_MODEL_PATH = os.path.join(MODELS_DIR, "hand_landmarker.task")

MESSAGES = [
    "PUT IT DOWN.",
    "CAUGHT IN THE ACT",
    "NOT TODAY, PAL",
    "ABORT MISSION",
    "HAND WHERE I CAN SEE IT",
    "THIS IS A SETUP",
    "STEP AWAY FROM THE VAPE",
    "DENIED",
]

# Face mesh landmark indices (same indexing as the classic 468/478-point mesh)
MOUTH_IDX = [13, 14, 61, 291]     # upper lip, lower lip, left corner, right corner
EYE_L_OUTER = 33
EYE_R_OUTER = 263

# Hand landmark indices used to approximate "hand center"
HAND_CENTER_IDX = [0, 5, 9, 13, 17]  # wrist + all four MCP knuckles

# A few hand-skeleton connections, just for a light visual overlay
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def ensure_models():
    os.makedirs(MODELS_DIR, exist_ok=True)
    for path, url, label in [
        (FACE_MODEL_PATH, FACE_MODEL_URL, "face landmarker"),
        (HAND_MODEL_PATH, HAND_MODEL_URL, "hand landmarker"),
    ]:
        if not os.path.exists(path):
            print(f"[puff patrol] Downloading {label} model (first run only)...")
            urllib.request.urlretrieve(url, path)
            print(f"[puff patrol] Saved to {path}")


def load_stats():
    today = time.strftime("%Y-%m-%d")
    stats = {"date": today, "count_today": 0, "count_all": 0,
             "best_streak_sec": 0, "last_detection_ts": None}
    if os.path.exists(STATS_FILE):
        try:
            with open(STATS_FILE, "r") as f:
                saved = json.load(f)
            stats["count_all"] = saved.get("count_all", 0)
            stats["best_streak_sec"] = saved.get("best_streak_sec", 0)
            stats["last_detection_ts"] = saved.get("last_detection_ts")
            if saved.get("date") == today:
                stats["count_today"] = saved.get("count_today", 0)
        except (json.JSONDecodeError, OSError):
            pass
    return stats


def save_stats(stats):
    try:
        with open(STATS_FILE, "w") as f:
            json.dump(stats, f)
    except OSError:
        pass


def fmt_duration(seconds):
    if seconds is None:
        return "--:--"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m"
    return f"{m:02d}:{s:02d}"


def beep(mute):
    """Generate and play a short two-tone siren without needing a sound file."""
    if mute or not AUDIO_AVAILABLE:
        return
    try:
        sample_rate = 44100
        duration = 0.5
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        freq = 900 if random.random() > 0.5 else 700
        tone = np.sin(freq * t * 2 * np.pi).astype(np.float32)
        sd.play(tone, sample_rate)
    except Exception:
        pass


def landmark_px(landmark, w, h):
    return np.array([landmark.x * w, landmark.y * h])


def get_mouth_center(face_landmarks, w, h):
    pts = [landmark_px(face_landmarks[i], w, h) for i in MOUTH_IDX]
    return np.mean(pts, axis=0)


def get_face_scale(face_landmarks, w, h):
    a = landmark_px(face_landmarks[EYE_L_OUTER], w, h)
    b = landmark_px(face_landmarks[EYE_R_OUTER], w, h)
    return max(np.linalg.norm(a - b), 1e-6)


def get_hand_center(hand_landmarks, w, h):
    pts = [landmark_px(hand_landmarks[i], w, h) for i in HAND_CENTER_IDX]
    return np.mean(pts, axis=0)


def draw_hand(frame, hand_landmarks, w, h):
    pts = [landmark_px(lm, w, h).astype(int) for lm in hand_landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (80, 220, 255), 1, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, tuple(p), 3, (60, 180, 255), -1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description="Puff Patrol - webcam hand-to-mouth watchdog")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--sensitivity", type=float, default=1.15,
                         help="detection radius as a multiple of eye distance; "
                              "lower = more sensitive (default 1.15)")
    parser.add_argument("--hold-frames", type=int, default=8,
                         help="consecutive frames hand must stay near mouth to trigger (default 8)")
    parser.add_argument("--cooldown", type=float, default=6.0,
                         help="seconds to wait after a trigger before it can fire again (default 6)")
    parser.add_argument("--mute", action="store_true", help="disable the siren sound")
    args = parser.parse_args()

    if not AUDIO_AVAILABLE and not args.mute:
        print("[puff patrol] 'sounddevice' not installed - running muted. "
              "Install with: pip install sounddevice")

    ensure_models()

    face_options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL_PATH),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
    )
    hand_options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
    )

    face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_options)
    hand_landmarker = mp_vision.HandLandmarker.create_from_options(hand_options)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[puff patrol] Could not open camera index {args.camera}")
        return

    stats = load_stats()
    session_start = time.time()
    near_frame_count = 0
    cooldown_until = 0.0
    flash_until = 0.0
    current_message = ""
    start_ms = time.time() * 1000

    print("[puff patrol] Armed. Press 'q' in the video window to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(time.time() * 1000 - start_ms)

            face_result = face_landmarker.detect_for_video(mp_image, timestamp_ms)
            hand_result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)

            status = "MONITORING"
            status_color = (120, 220, 90)  # BGR green

            now = time.time()
            in_cooldown = now < cooldown_until

            if face_result.face_landmarks:
                face_landmarks = face_result.face_landmarks[0]
                mouth_center = get_mouth_center(face_landmarks, w, h)
                face_scale = get_face_scale(face_landmarks, w, h)
                threshold_px = face_scale * args.sensitivity

                cv2.circle(frame, tuple(mouth_center.astype(int)), int(threshold_px), (90, 200, 255), 1)

                hand_near = False
                if hand_result.hand_landmarks and not in_cooldown:
                    for hand_landmarks in hand_result.hand_landmarks:
                        hand_center = get_hand_center(hand_landmarks, w, h)
                        dist = np.linalg.norm(hand_center - mouth_center)
                        if dist < threshold_px:
                            hand_near = True
                        draw_hand(frame, hand_landmarks, w, h)
                elif hand_result.hand_landmarks:
                    for hand_landmarks in hand_result.hand_landmarks:
                        draw_hand(frame, hand_landmarks, w, h)

                if hand_near and not in_cooldown:
                    near_frame_count += 1
                else:
                    near_frame_count = max(0, near_frame_count - 1)

                if near_frame_count >= args.hold_frames and not in_cooldown:
                    # TRIGGER
                    current_message = random.choice(MESSAGES)
                    beep(args.mute)
                    stats["count_today"] += 1
                    stats["count_all"] += 1
                    last_ts = stats.get("last_detection_ts")
                    ref_ts = last_ts if last_ts else session_start
                    gap = now - ref_ts
                    if gap > stats.get("best_streak_sec", 0):
                        stats["best_streak_sec"] = gap
                    stats["last_detection_ts"] = now
                    save_stats(stats)
                    cooldown_until = now + args.cooldown
                    flash_until = now + 1.0
                    near_frame_count = 0
                    print(f"[puff patrol] {current_message}  (today: {stats['count_today']}, "
                          f"all-time: {stats['count_all']})")

            if in_cooldown:
                status = "COOLDOWN"
                status_color = (0, 165, 255)
            elif now < flash_until:
                status = "DETECTED"
                status_color = (60, 60, 255)

            # ---- overlay HUD ----
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 70), (26, 20, 10), -1)
            frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

            cv2.putText(frame, "PUFF PATROL", (14, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"STATUS: {status}", (14, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 1)

            last_ts = stats.get("last_detection_ts")
            since = fmt_duration(now - last_ts) if last_ts else fmt_duration(now - session_start)
            info_line = (f"today: {stats['count_today']}   "
                          f"all-time: {stats['count_all']}   "
                          f"since last: {since}   "
                          f"best streak: {fmt_duration(stats.get('best_streak_sec'))}")
            cv2.putText(frame, info_line, (max(10, w - 620), 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 210, 220), 1)

            if now < flash_until:
                red_flash = frame.copy()
                cv2.rectangle(red_flash, (0, 0), (w, h), (0, 0, 255), -1)
                frame = cv2.addWeighted(red_flash, 0.18, frame, 0.82, 0)
                text_size = cv2.getTextSize(current_message, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)[0]
                tx = (w - text_size[0]) // 2
                ty = h // 2
                cv2.putText(frame, current_message, (tx, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 4, cv2.LINE_AA)
                cv2.putText(frame, current_message, (tx, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (60, 60, 255), 2, cv2.LINE_AA)

            cv2.imshow("Puff Patrol", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        face_landmarker.close()
        hand_landmarker.close()
        save_stats(stats)
        print("[puff patrol] Stood down. Stats saved to", STATS_FILE)


if __name__ == "__main__":
    main()