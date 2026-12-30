# app.py (v2 - FINAL, no deprecation warnings)
# Streamlit web app: real-time face attendance via browser webcam (WebRTC).
#
# Run:
#   python -m streamlit run src/app.py
#
# Then open http://localhost:8501 in Edge/Chrome.

import os
import time
import datetime
import csv
from threading import Lock

import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

import cv2
import numpy as np
import pandas as pd
import av

from dataset_loader import preprocess_face

# ---- Config ----
MODEL_PATH = "lbph_model.yml"
CSV_PATH = "students.csv"
OUTPUT_DIR = "output"

RECOGNITION_THRESHOLD = 70.0
HAAR_SCALE_FACTOR = 1.2
HAAR_MIN_NEIGHBORS = 6
HAAR_MIN_SIZE = (100, 100)
DEDUP_WINDOW_SECONDS = 60
CSV_COLUMNS = ["name", "student_id", "time", "confidence"]

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)


# ---- Helpers ----
@st.cache_resource
def load_models():
    """Load LBPH model, Haar cascade, and student metadata (cached)."""
    df = pd.read_csv(CSV_PATH)
    label_to_info = {
        int(r["label_id"]): (str(r["name"]), str(r["student_id"]))
        for _, r in df.iterrows()
    }
    total_students = len(df)

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    return recognizer, cascade, label_to_info, total_students


def get_csv_path():
    today = datetime.date.today().strftime("%Y-%m-%d")
    return os.path.join(OUTPUT_DIR, f"attendance_{today}.csv")


def load_today_attendance():
    path = get_csv_path()
    if not os.path.exists(path):
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_to_csv(name, student_id, confidence):
    path = get_csv_path()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(CSV_COLUMNS)
        writer.writerow([
            name,
            student_id,
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            f"{confidence:.2f}",
        ])


# ---- Video processor ----
class FaceAttendanceProcessor(VideoProcessorBase):
    def __init__(self):
        self.recognizer, self.cascade, self.label_to_info, self.total_students = load_models()
        self.lock = Lock()
        self.last_logged = {}     # student_id -> timestamp
        self.checked_in = {}      # student_id -> (name, time_str)

    def _log_attendance(self, name, student_id, confidence):
        now = time.time()
        last = self.last_logged.get(student_id, 0)
        if (now - last) < DEDUP_WINDOW_SECONDS:
            return False
        append_to_csv(name, student_id, confidence)
        self.last_logged[student_id] = now
        self.checked_in[student_id] = (
            name,
            datetime.datetime.now().strftime("%H:%M:%S"),
        )
        return True

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=HAAR_SCALE_FACTOR,
            minNeighbors=HAAR_MIN_NEIGHBORS,
            minSize=HAAR_MIN_SIZE,
        )

        for (x, y, w, h) in faces:
            face_crop = img[y:y + h, x:x + w]
            if face_crop.size == 0:
                continue

            proc = preprocess_face(face_crop)

            try:
                label, distance = self.recognizer.predict(proc)
            except Exception:
                label, distance = -1, 999.0

            if not np.isfinite(distance) or distance > 1e6:
                label, distance = -1, 999.0

            valid = (label >= 0) and (distance <= RECOGNITION_THRESHOLD)

            if valid and label in self.label_to_info:
                name, student_id = self.label_to_info[label]
                color = (0, 255, 0)
                text = f"{name} ({student_id}) d={distance:.1f}"
                logged = self._log_attendance(name, student_id, distance)
                if logged:
                    text += " [CHECKED IN]"
            else:
                color = (0, 0, 255)
                text = f"Unknown d={distance:.1f}"

            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
            cv2.putText(img, text, (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")


# ---- Streamlit UI ----
def main():
    st.set_page_config(page_title="Face Attendance System", layout="wide")
    st.title("🎓 Face Attendance System")
    st.caption("Real-time face detection & recognition (LBPH) via browser webcam")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Live Webcam")
        webrtc_streamer(
            key="face-attendance",
            video_processor_factory=FaceAttendanceProcessor,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={
                "video": True,
                "audio": False,
            },
            async_processing=True,
        )

    with col2:
        st.subheader("📋 Checked-in Today")
        rows = load_today_attendance()
        _, _, _, total_students = load_models()
        st.metric("Total Checked In", f"{len(rows)} / {total_students}")

        if rows:
            # Use new 'width' parameter (no deprecation warning)
            st.dataframe(pd.DataFrame(rows), width="stretch", height=300)
        else:
            st.info("No one checked in yet.")

        st.subheader("ℹ️ Info")
        st.markdown(
            f"""
            - **Model**: `models/lbph_model.yml`
            - **Threshold**: {RECOGNITION_THRESHOLD}
            - **Dedup window**: {DEDUP_WINDOW_SECONDS}s
            - **CSV output**: `{get_csv_path()}`
            """
        )

        if st.button("🔄 Refresh attendance list"):
            st.rerun()

        csv_path = get_csv_path()
        if os.path.exists(csv_path):
            with open(csv_path, "rb") as f:
                csv_bytes = f.read()
        else:
            csv_bytes = b""

        st.download_button(
            "📥 Download today's CSV",
            data=csv_bytes,
            file_name=os.path.basename(csv_path),
            mime="text/csv",
        )


if __name__ == "__main__":
    main()