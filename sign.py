import os
import json
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

# TensorFlow is heavy; import lazily where possible but keep simple for this app.
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, LSTM, TimeDistributed, Dropout
from sklearn.model_selection import train_test_split


LABELS = ["HELLO", "THANK_YOU", "YES", "NO", "HELP"]
DATASET_DIR = Path("dataset")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "sign_model.keras"
LABEL_PATH = MODEL_DIR / "labels.json"
ACCURACY_GRAPH = Path("accuracy_graph.png")

FRAMES = 20
IMG_SIZE = 64
RECORD_SECONDS = 2
FPS = 20

DATASET_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)


st.set_page_config(page_title="Sign Language Recognition", layout="wide")
st.title("Sign Language Recognition (CNN + LSTM)")


@st.cache_resource(show_spinner=False)
def get_cached_model(model_mtime: float, label_mtime: float):
    model = load_model(MODEL_PATH)
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    return model, labels


def load_trained_model():
    if not MODEL_PATH.exists() or not LABEL_PATH.exists():
        return None, None
    return get_cached_model(MODEL_PATH.stat().st_mtime, LABEL_PATH.stat().st_mtime)


def extract_frames(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while len(frames) < FRAMES:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = frame / 255.0
        frames.append(frame)
    cap.release()

    if not frames:
        return None
    while len(frames) < FRAMES:
        frames.append(frames[-1])
    return np.array(frames[:FRAMES], dtype=np.float32)


def dataset_summary():
    summary = {}
    total = 0
    for label in LABELS:
        folder = DATASET_DIR / label
        count = len(list(folder.glob("*.avi"))) if folder.exists() else 0
        summary[label] = count
        total += count
    return summary, total


def load_dataset():
    X, y = [], []
    for label_index, label in enumerate(LABELS):
        folder = DATASET_DIR / label
        if not folder.exists():
            continue
        for video in folder.glob("*.avi"):
            frames = extract_frames(video)
            if frames is not None:
                X.append(frames)
                y.append(label_index)
    if not X:
        return None, None
    return np.array(X), np.array(y)


def build_model(number_of_classes: int):
    model = Sequential([
        TimeDistributed(
            Conv2D(32, (3, 3), activation="relu", padding="same"),
            input_shape=(FRAMES, IMG_SIZE, IMG_SIZE, 3),
        ),
        TimeDistributed(MaxPooling2D((2, 2))),
        TimeDistributed(Conv2D(64, (3, 3), activation="relu", padding="same")),
        TimeDistributed(MaxPooling2D((2, 2))),
        TimeDistributed(Flatten()),
        LSTM(64),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dense(number_of_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def record_video(label: str, progress_placeholder, frame_placeholder, status_placeholder):
    save_dir = DATASET_DIR / label
    save_dir.mkdir(parents=True, exist_ok=True)
    existing = len(list(save_dir.glob("*.avi")))
    video_number = existing + 1
    filename = save_dir / f"{label}_{video_number}.avi"

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return False, "Camera not available."

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    writer = cv2.VideoWriter(str(filename), cv2.VideoWriter_fourcc(*"XVID"), FPS, (width, height))

    start_time = time.time()
    total_frames = RECORD_SECONDS * FPS
    written = 0

    try:
        while written < total_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            writer.write(frame)
            written += 1

            elapsed = time.time() - start_time
            remaining = max(0.0, RECORD_SECONDS - elapsed)
            progress_placeholder.progress(min(written / total_frames, 1.0), text=f"Recording... {remaining:.1f}s left")
            display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            cv2.putText(display, "RECORDING", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            frame_placeholder.image(display, channels="RGB", use_column_width=True)
    finally:
        writer.release()
        cap.release()

    if written == 0:
        if filename.exists():
            filename.unlink()
        return False, "No frames captured from camera."

    status_placeholder.success(f"Saved: {filename.name}")
    return True, str(filename)


def train_model_ui(epochs: int, batch_size: int, test_size: float):
    X, y = load_dataset()
    if X is None:
        st.error("No videos found. Collect data first.")
        return

    unique, counts = np.unique(y, return_counts=True)
    if len(unique) < 2:
        st.error("Collect videos for at least 2 different labels.")
        return
    if np.min(counts) < 2:
        st.error("Collect at least 2 videos for each label you want to train.")
        return

    st.write(f"Dataset shape: `{X.shape}`")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    model = build_model(len(LABELS))

    chart_placeholder = st.empty()
    status_placeholder = st.empty()
    progress_bar = st.progress(0.0, text="Training...")
    history_acc, history_val_acc = [], []

    class StreamlitCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            history_acc.append(float(logs.get("accuracy", 0)))
            history_val_acc.append(float(logs.get("val_accuracy", 0)))
            progress_bar.progress((epoch + 1) / epochs, text=f"Epoch {epoch + 1}/{epochs}")
            chart_placeholder.line_chart({"train_accuracy": history_acc, "val_accuracy": history_val_acc})
            status_placeholder.info(
                f"Epoch {epoch + 1}: acc={logs.get('accuracy', 0):.3f}, val_acc={logs.get('val_accuracy', 0):.3f}, loss={logs.get('loss', 0):.3f}"
            )

    with st.spinner("Training model..."):
        model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_test, y_test),
            callbacks=[StreamlitCallback()],
            verbose=0,
        )

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    model.save(MODEL_PATH)
    with open(LABEL_PATH, "w", encoding="utf-8") as f:
        json.dump(LABELS, f)

    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot(history_acc, label="Training Accuracy")
        ax.plot(history_val_acc, label="Validation Accuracy")
        ax.set_title("CNN + LSTM Training Accuracy")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.legend()
        fig.savefig(ACCURACY_GRAPH)
        plt.close(fig)
    except Exception:
        pass

    get_cached_model.clear()
    st.success(f"Training complete. Test accuracy: {accuracy * 100:.2f}% | loss: {loss:.4f}")
    st.caption(f"Model saved to `{MODEL_PATH}`")


def realtime_recognition_ui(confidence_threshold: float, camera_index: int):
    model, labels = load_trained_model()
    if model is None:
        st.warning("Model not found. Train the model first.")
        return

    run = st.checkbox("Start camera", value=False)
    frame_placeholder = st.empty()
    info_placeholder = st.empty()

    if not run:
        st.info("Enable 'Start camera' to begin real-time recognition.")
        return

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        st.error(f"Camera {camera_index} not available.")
        return

    sequence = []
    try:
        while st.session_state.get("_realtime_running", True) and run:
            # Checkbox state is read on rerun; this loop runs within a single run.
            # We rely on Streamlit interrupting the script on rerun/stop.
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to read from camera.")
                break

            frame = cv2.flip(frame, 1)
            resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            resized = resized / 255.0
            sequence.append(resized)
            if len(sequence) > FRAMES:
                sequence.pop(0)

            text = "Collecting frames..."
            confidence = 0.0
            if len(sequence) == FRAMES:
                input_data = np.expand_dims(np.array(sequence, dtype=np.float32), axis=0)
                prediction = model.predict(input_data, verbose=0)
                class_index = int(np.argmax(prediction))
                confidence = float(prediction[0][class_index])
                text = labels[class_index] if confidence >= confidence_threshold else "Unknown"

            display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            cv2.putText(display, f"Sign: {text}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(display, f"Confidence: {confidence * 100:.1f}%", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            frame_placeholder.image(display, channels="RGB", use_column_width=True)
            info_placeholder.caption(f"Prediction: **{text}** ({confidence * 100:.1f}%)")
            time.sleep(0.01)
    finally:
        cap.release()


with st.sidebar:
    st.header("Settings")
    camera_index = st.number_input("Camera index", min_value=0, max_value=10, value=0, step=1)
    confidence_threshold = st.slider("Confidence threshold", 0.0, 1.0, 0.60, 0.05)
    st.divider()
    st.caption("Dataset and model are stored in the current working directory.")

summary, total = dataset_summary()
col1, col2, col3 = st.columns(3)
col1.metric("Total videos", total)
col2.metric("Labels", len(LABELS))
col3.metric("Model", "Ready" if MODEL_PATH.exists() else "Missing")

tab_collect, tab_train, tab_recognize, tab_data = st.tabs(["Collect", "Train", "Real-time Recognition", "Dataset"])

with tab_collect:
    st.subheader("Collect sign videos")
    st.write("Records a short video from the selected camera and saves it under the chosen label.")
    label = st.selectbox("Label", LABELS)
    if st.button("Record 2-second video", type="primary"):
        progress_placeholder = st.empty()
        frame_placeholder = st.empty()
        status_placeholder = st.empty()
        ok, msg = record_video(label, progress_placeholder, frame_placeholder, status_placeholder)
        if not ok:
            st.error(msg)
        st.rerun()

with tab_train:
    st.subheader("Train CNN + LSTM model")
    s, t = dataset_summary()
    st.write({k: v for k, v in s.items()})
    epochs = st.slider("Epochs", 1, 50, 15, 1)
    batch_size = st.select_slider("Batch size", options=[2, 4, 8, 16], value=4)
    test_size = st.slider("Test split", 0.1, 0.5, 0.2, 0.05)
    if st.button("Train model", type="primary"):
        train_model_ui(epochs=epochs, batch_size=batch_size, test_size=test_size)
    if ACCURACY_GRAPH.exists():
        st.image(str(ACCURACY_GRAPH), caption="Last saved accuracy graph", use_column_width=True)

with tab_recognize:
    st.subheader("Real-time recognition")
    st.write("Uses OpenCV to capture frames from the local camera and runs the trained CNN+LSTM model.")
    realtime_recognition_ui(confidence_threshold=confidence_threshold, camera_index=int(camera_index))

with tab_data:
    st.subheader("Dataset overview")
    s, _ = dataset_summary()
    st.dataframe(
        [{"label": k, "videos": v, "path": str((DATASET_DIR / k).resolve())} for k, v in s.items()],
        use_container_width=True,
    )
    st.write("Model files")
    st.code(f"{MODEL_PATH.resolve()}\n{LABEL_PATH.resolve()}", language="text")
