# recognize.py (v5 - FINAL with attendance logging)
# Purpose: real-time face detection + recognition + attendance logging.
#
# Features (per course design spec):
#   1. Haar Cascade face detection
#   2. LBPH face recognition with threshold
#   3. Time-window deduplication (same person not logged twice within 60s)
#   4. CSV logging -> output/attendance_YYYY-MM-DD.csv
#   5. Live GUI panel: today's checked-in list + total count
#   6. Daily query on startup: show existing attendance for today
#   7. Final summary on quit
#
# Press 'q' to quit, 's' to save screenshot.

import os
import time
import datetime
import csv
import cv2
import numpy as np
import pandas as pd

from dataset_loader import preprocess_face

# ---- Config ----
MODEL_PATH = "models/lbph_model.yml"
CSV_PATH = "students.csv"
OUTPUT_DIR = "output"

# Recognition
RECOGNITION_THRESHOLD = 70.0      # LBPH distance threshold (tuned)
HAAR_SCALE_FACTOR = 1.2
HAAR_MIN_NEIGHBORS = 6
HAAR_MIN_SIZE = (100, 100)
MAX_VALID_DISTANCE = 1e6

# Attendance logic
DEDUP_WINDOW_SECONDS = 60         # same person not logged twice within 60s
CSV_COLUMNS = ["name", "student_id", "time", "confidence"]


def load_label_mapping():
    """students.csv -> {label_id: (name, student_id)}"""
    df = pd.read_csv(CSV_PATH)
    return {
        int(r["label_id"]): (str(r["name"]), str(r["student_id"]))
        for _, r in df.iterrows()
    }


def load_all_students_count():
    """Total students in CSV (for attendance percentage)."""
    df = pd.read_csv(CSV_PATH)
    return len(df)


def get_today_str():
    return datetime.date.today().strftime("%Y-%m-%d")


def get_csv_path():
    return os.path.join(OUTPUT_DIR, f"attendance_{get_today_str()}.csv")


def load_today_attendance():
    """Read today's attendance CSV if exists -> set of student_ids."""
    path = get_csv_path()
    if not os.path.exists(path):
        return set()
    ids = set()
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ids.add(row["student_id"])
    return ids


def append_to_csv(name, student_id, confidence):
    """Append one attendance row to today's CSV."""
    path = get_csv_path()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    file_exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(CSV_COLUMNS)
        writer.writerow([
            name,
            student_id,
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            f"{confidence:.2f}",
        ])


def draw_hud(frame, fps, n_faces, threshold):
    """Top HUD bar."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 90), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

    cv2.putText(frame, f"FPS: {fps:.1f}  |  Faces: {n_faces}  |  Threshold: {threshold:.0f}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(frame, "Press 's' = screenshot, 'q' = quit",
                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)


def draw_attendance_panel(frame, checked_in_info, total_students):
    """Bottom-left panel: list of checked-in people + statistics."""
    h, w = frame.shape[:2]
    panel_w = 320
    panel_h = min(60 + 28 * max(len(checked_in_info), 1), h - 120)
    x0, y0 = 10, h - panel_h - 10

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Header
    cv2.putText(frame, f"Checked-in today: {len(checked_in_info)}/{total_students}",
                (x0 + 10, y0 + 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 255), 1)

    # List
    y = y0 + 50
    for sid, (nm, t) in list(checked_in_info.items())[-8:]:   # show last 8 max
        cv2.putText(frame, f"- {nm} ({sid}) {t}",
                    (x0 + 15, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1)
        y += 26


def main():
    label_to_info = load_label_mapping()
    total_students = load_all_students_count()
    print(f"Loaded {len(label_to_info)} students from CSV (total: {total_students})")

    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found: {MODEL_PATH}")
        return
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)
    print(f"Model loaded: {MODEL_PATH}")

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print(f"[ERROR] Haar cascade failed: {cascade_path}")
        return
    print("Haar cascade loaded")

    # ---- Daily query on startup ----
    today_ids = load_today_attendance()
    print(f"\nAttendance file: {get_csv_path()}")
    print(f"Already checked in today: {len(today_ids)} student(s)")
    if today_ids:
        for sid in sorted(today_ids):
            name = next((nm for _, (nm, s) in label_to_info.items() if s == sid), "?")
            print(f"  - {name} ({sid})")

    # Track already-logged students -> {student_id: (name, last_time_str)}
    checked_in_info = {}
    for sid in today_ids:
        nm = next((n for _, (n, s) in label_to_info.items() if s == sid), "?")
        checked_in_info[sid] = (nm, "earlier")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print(f"\n=== Real-time Recognition + Attendance (v5 FINAL) ===")
    print(f"Threshold: {RECOGNITION_THRESHOLD}, dedup window: {DEDUP_WINDOW_SECONDS}s")
    print("Press 'q' to quit, 's' to save screenshot.\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fps = 0.0
    last_time = time.time()
    frame_count = 0
    last_print_frame = -1000

    # For dedup: track last seen time per student_id
    last_logged_time = {}   # {student_id: float timestamp}

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame.")
            break

        frame_count += 1
        now = time.time()
        dt = now - last_time
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt
        last_time = now

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces_rect = face_cascade.detectMultiScale(
            gray,
            scaleFactor=HAAR_SCALE_FACTOR,
            minNeighbors=HAAR_MIN_NEIGHBORS,
            minSize=HAAR_MIN_SIZE,
        )

        for (x, y, w, h) in faces_rect:
            face_crop = frame[y:y + h, x:x + w]
            if face_crop.size == 0:
                continue

            face_proc = preprocess_face(face_crop)

            try:
                label, distance = recognizer.predict(face_proc)
            except Exception as e:
                print(f"[WARN] predict failed: {e}")
                continue

            # Clamp overflow
            if not np.isfinite(distance) or distance > 1e6:
                label = -1
                distance = 999.0

            if frame_count - last_print_frame >= 15:
                print(f"[RAW] label={label} d={distance:.2f} (thr={RECOGNITION_THRESHOLD})")
                last_print_frame = frame_count

            valid = (label >= 0) and (distance < MAX_VALID_DISTANCE)
            recognized = valid and (distance <= RECOGNITION_THRESHOLD) and (label in label_to_info)

            if recognized:
                name, student_id = label_to_info[label]
                color = (0, 255, 0)
                text = f"{name} ({student_id}) d={distance:.1f}"

                # ---- Deduplication check ----
                last_ts = last_logged_time.get(student_id, 0)
                if (now - last_ts) >= DEDUP_WINDOW_SECONDS:
                    # Log to CSV
                    append_to_csv(name, student_id, distance)
                    last_logged_time[student_id] = now

                    # Update GUI list
                    checked_in_info[student_id] = (
                        name,
                        datetime.datetime.now().strftime("%H:%M:%S")
                    )
                    print(f"[LOG] {name} ({student_id}) checked in at {checked_in_info[student_id][1]}")
                else:
                    remaining = int(DEDUP_WINDOW_SECONDS - (now - last_ts))
                    print(f"[DEDUP] {name} already logged, wait {remaining}s")
            else:
                color = (0, 0, 255)
                if valid:
                    text = f"Unknown d={distance:.1f}"
                else:
                    text = "Unknown"

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, text, (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # ---- GUI overlays ----
        draw_hud(frame, fps, len(faces_rect), RECOGNITION_THRESHOLD)
        draw_attendance_panel(frame, checked_in_info, total_students)

        cv2.imshow("Face Attendance - Recognition + Logging (press q to quit)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("\nQuit requested.")
            break
        elif key == ord("s"):
            shot_path = os.path.join(OUTPUT_DIR, f"screenshot_{frame_count:05d}.png")
            cv2.imwrite(shot_path, frame)
            print(f"[screenshot] saved: {shot_path}")

    cap.release()
    cv2.destroyAllWindows()

    # ---- Final summary ----
    print("\n=== Attendance Summary (Today) ===")
    print(f"Total checked in: {len(checked_in_info)}/{total_students}")
    for sid, (nm, t) in checked_in_info.items():
        print(f"  - {nm} ({sid}) @ {t}")
    print(f"CSV saved at: {get_csv_path()}")
    print("Resources released.")


if __name__ == "__main__":
    main()