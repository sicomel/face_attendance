# dataset_loader.py (v2 - safety check uint8)
# Purpose: load all face images from dataset/face/, apply mandatory preprocessing,
# and return them ready for LBPH training.
#
# Required preprocessing (per course design spec):
#   1. Grayscale conversion           -> cv2.cvtColor
#   2. Histogram equalization / CLAHE -> lighting normalization
#   3. Scale normalization            -> resize to 200x200
#   4. Denoising filter               -> GaussianBlur
#
# Revision v2:
#   - Force output to uint8 + 2D shape (fix LBPH overflow 1.79e+308)
#   - Handle grayscale input safely

import os
import cv2
import numpy as np
import pandas as pd

# ---- Config (centralized, easy to tune) ----
DATASET_ROOT = "dataset_small/face"
CSV_PATH = "students.csv"
TARGET_SIZE = (200, 200)          # uniform size for LBPH
USE_CLAHE = True                  # use CLAHE instead of plain equalizeHist

# CLAHE parameters: clipLimit + tileGridSize
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)


def load_students():
    """Read students.csv -> dict {folder_name: label_id}."""
    df = pd.read_csv(CSV_PATH)
    mapping = {
        str(r["name"]).strip().lower(): int(r["label_id"])
        for _, r in df.iterrows()
    }
    return mapping


def preprocess_face(img, use_clahe=USE_CLAHE):
    """
    Apply mandatory preprocessing to a single face image.
    Steps: grayscale -> CLAHE/equalize -> resize -> blur.
    ALWAYS returns 2D uint8 (200, 200) — safe for LBPH.
    """
    # 1. Grayscale (handle BGR or already-gray)
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # 2. Histogram equalization / CLAHE
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
        gray = clahe.apply(gray)
    else:
        gray = cv2.equalizeHist(gray)

    # 3. Resize to uniform size
    gray = cv2.resize(gray, TARGET_SIZE, interpolation=cv2.INTER_AREA)

    # 4. Denoise
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # 5. SAFETY: force uint8 + ensure 2D shape
    gray = np.asarray(gray, dtype=np.uint8)
    if gray.ndim == 3:
        gray = gray[:, :, 0]

    return gray


def load_dataset():
    """
    Load all images, apply preprocessing, return (faces, labels).
    - faces  : list of 200x200 uint8 grayscale images
    - labels : list of int label_ids
    """
    name_to_label = load_students()
    faces = []
    labels = []
    per_person_count = {}

    for person in sorted(os.listdir(DATASET_ROOT)):
        person_dir = os.path.join(DATASET_ROOT, person)
        if not os.path.isdir(person_dir):
            continue

        key = person.lower()
        if key not in name_to_label:
            print(f"  [WARN] folder '{person}' not found in students.csv — skipped")
            continue

        label = name_to_label[key]
        count = 0

        for fname in os.listdir(person_dir):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            img_path = os.path.join(person_dir, fname)
            img = cv2.imread(img_path)
            if img is None:
                continue

            face = preprocess_face(img)
            faces.append(face)
            labels.append(label)
            count += 1

        per_person_count[person] = count
        print(f"  loaded {person:10s} -> label={label}, count={count}")

    print(f"\nTotal loaded: {len(faces)} faces")
    return faces, labels, per_person_count


if __name__ == "__main__":
    # Quick test: load dataset and report summary
    print("=== Dataset Loader Test ===\n")
    faces, labels, counts = load_dataset()
    print("\n--- Summary ---")
    print(f"Total persons: {len(counts)}")
    print(f"Total faces  : {len(faces)}")
    print(f"Sample shape : {faces[0].shape}  (expect 200x200)")
    print(f"Sample dtype : {faces[0].dtype}  (expect uint8)")