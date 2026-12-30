# evaluate_conditions.py
# Purpose: measure recognition accuracy under 4 lighting conditions
#   (normal, side_light, backlight, glasses) and compare CLAHE vs no-CLAHE.
#
# Procedure:
#   1. For each condition, run webcam for N frames.
#   2. Count how many times the detected face is recognized correctly.
#   3. Compute accuracy = recognized / total_frames_with_face.
#   4. Repeat with CLAHE disabled to compare.
#   5. Save results to output/evaluation_report.csv
#
# User drives the evaluation by moving their face in front of webcam
# during each condition block. Press SPACE to start, 'q' to skip.

import os
import time
import csv
import cv2
import numpy as np
import pandas as pd

from dataset_loader import preprocess_face

MODEL_PATH = "models/lbph_model.yml"
CSV_PATH = "students.csv"
OUTPUT_DIR = "output"
EVAL_CSV = os.path.join(OUTPUT_DIR, "evaluation_report.csv")

RECOGNITION_THRESHOLD = 70.0
HAAR_SCALE_FACTOR = 1.2
HAAR_MIN_NEIGHBORS = 6
HAAR_MIN_SIZE = (100, 100)

FRAMES_PER_CONDITION = 60      # frames to collect per condition
CONDITIONS = ["normal", "side_light", "backlight", "glasses"]


def load_label_mapping():
    df = pd.read_csv(CSV_PATH)
    return {
        int(r["label_id"]): (str(r["name"]), str(r["student_id"]))
        for _, r in df.iterrows()
    }


def evaluate_one_condition(recognizer, face_cascade, condition, target_label,
                            use_clahe):
    """
    Run webcam for FRAMES_PER_CONDITION frames, count recognized vs total.
    Returns (accuracy, avg_confidence, n_frames_with_face).
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return 0.0, 0.0, 0

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print(f"\n>>> Condition: {condition} (CLAHE={use_clahe})")
    print(f"    Show your face ({target_label}) to the camera.")
    print("    Press SPACE to start, or 'q' to skip this condition.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.putText(frame, f"Ready: {condition} | SPACE=start, q=skip",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2)
        cv2.imshow("Evaluation - get ready", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            break
        if key == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            return 0.0, 0.0, 0

    cv2.destroyAllWindows()

    total_frames = 0
    recognized_frames = 0
    confidences = []

    print("    Recording... keep your face in frame.")

    while total_frames < FRAMES_PER_CONDITION:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, HAAR_SCALE_FACTOR, HAAR_MIN_NEIGHBORS, minSize=HAAR_MIN_SIZE
        )

        if len(faces) > 0:
            x, y, w, h = faces[0]
            face_crop = frame[y:y + h, x:x + w]
            proc = preprocess_face(face_crop, use_clahe=use_clahe)
            try:
                label, dist = recognizer.predict(proc)
            except Exception:
                label, dist = -1, 999.0

            total_frames += 1
            if label == target_label and dist <= RECOGNITION_THRESHOLD:
                recognized_frames += 1
                confidences.append(dist)

            cv2.rectangle(frame, (x, y), (x + w, y + h),
                          (0, 255, 0) if label == target_label and dist <= RECOGNITION_THRESHOLD
                          else (0, 0, 255), 2)
            cv2.putText(frame, f"label={label} d={dist:.1f}",
                        (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0) if label == target_label else (0, 0, 255), 2)

        cv2.putText(frame, f"{condition}: {total_frames}/{FRAMES_PER_CONDITION}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.imshow(f"Eval - {condition}", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    acc = recognized_frames / total_frames if total_frames > 0 else 0.0
    avg_conf = float(np.mean(confidences)) if confidences else 999.0
    print(f"    Result: acc={acc*100:.1f}%, avg_conf={avg_conf:.2f}, "
          f"frames={total_frames}")
    return acc, avg_conf, total_frames


def main():
    label_to_info = load_label_mapping()
    print(f"Loaded {len(label_to_info)} students")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    # Ask which student to evaluate as
    name_input = input("Which student to test? (e.g. idat): ").strip().lower()
    target_label = None
    for lbl, (nm, sid) in label_to_info.items():
        if nm.lower() == name_input:
            target_label = lbl
            print(f"Target: {nm} (label={lbl}, student_id={sid})")
            break
    if target_label is None:
        print("Name not found in CSV. Abort.")
        return

    results = []
    for cond in CONDITIONS:
        for use_clahe in [True, False]:
            acc, avg_conf, n = evaluate_one_condition(
                recognizer, face_cascade, cond, target_label, use_clahe
            )
            results.append({
                "condition": cond,
                "clahe": use_clahe,
                "accuracy": round(acc * 100, 2),
                "avg_confidence": round(avg_conf, 2),
                "frames_with_face": n,
            })

    # Save report
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(EVAL_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "condition", "clahe", "accuracy", "avg_confidence", "frames_with_face"
        ])
        writer.writeheader()
        writer.writerows(results)

    print("\n=== Evaluation Report ===")
    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    print(f"\nSaved: {EVAL_CSV}")


if __name__ == "__main__":
    main()