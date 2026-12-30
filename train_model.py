# train_model.py
# Purpose: train LBPH face recognizer on the preprocessed dataset and save model.
#
# LBPH (Local Binary Patterns Histograms) is chosen because:
#   - Works well with small/medium datasets
#   - Robust to lighting changes (after CLAHE)
#   - Model file is small and fast to train
#
# Parameters explained:
#   radius      : distance from center pixel to neighbors (default 1)
#   neighbors   : number of sampling points around center (default 8)
#   grid_x/y    : number of cells in horizontal/vertical direction (default 8x8)
#   threshold   : distance threshold for prediction (higher = stricter match)
#
# Note: LBPH confidence here is actually a DISTANCE (lower = better match).
# A common threshold range is 50-80; we will tune later during recognition.

import os
import time
import cv2
import numpy as np

# Import our dataset loader module
from dataset_loader import load_dataset

# ---- Config ----
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "lbph_model.yml")

# LBPH parameters (tuned for our dataset size ~1246 images, 9 persons)
LBPH_RADIUS = 1
LBPH_NEIGHBORS = 8
LBPH_GRID_X = 8
LBPH_GRID_Y = 8
LBPH_THRESHOLD = 70.0   # baseline; will tune in recognition step


def main():
    print("=== Training LBPH Model ===\n")

    # 1. Load dataset (already preprocessed)
    faces, labels, counts = load_dataset()

    if len(faces) == 0:
        print("[ERROR] No faces loaded. Check dataset path and CSV.")
        return

    # 2. Convert to numpy arrays (required by LBPH.train)
    faces_arr = np.array(faces, dtype=np.uint8)
    labels_arr = np.array(labels, dtype=np.int32)
    print(f"\nTraining on {len(faces_arr)} faces, {len(counts)} persons")

    # 3. Create LBPH recognizer
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=LBPH_RADIUS,
        neighbors=LBPH_NEIGHBORS,
        grid_x=LBPH_GRID_X,
        grid_y=LBPH_GRID_Y,
        threshold=LBPH_THRESHOLD,
    )

    # 4. Train
    start = time.time()
    recognizer.train(faces_arr, labels_arr)
    elapsed = time.time() - start
    print(f"Training time: {elapsed:.2f} seconds")

    # 5. Save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    recognizer.save(MODEL_PATH)
    size_kb = os.path.getsize(MODEL_PATH) / 1024.0
    print(f"Model saved to: {MODEL_PATH} ({size_kb:.1f} KB)")

    # 6. Quick sanity check: predict one random sample per person
    print("\n--- Sanity Check (predict sample per person) ---")
    label_to_name = {v: k for k, v in __import__("pandas").read_csv("students.csv")
                     .set_index("label_id")["name"].to_dict().items()}

    # Reload model to verify save/load works
    reloaded = cv2.face.LBPHFaceRecognizer_create()
    reloaded.read(MODEL_PATH)

    # Pick the first image of each label
    seen = set()
    for face, lbl in zip(faces_arr, labels_arr):
        if lbl in seen:
            continue
        seen.add(lbl)

        pred_label, distance = reloaded.predict(face)
        name_true = label_to_name.get(int(lbl), str(lbl))
        name_pred = label_to_name.get(int(pred_label), str(pred_label))
        status = "OK" if pred_label == lbl else "WRONG"
        print(f"  [{status}] true={name_true:8s} pred={name_pred:8s} distance={distance:.2f}")

        if len(seen) == len(counts):
            break


if __name__ == "__main__":
    main()