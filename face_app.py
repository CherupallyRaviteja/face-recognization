import cv2
import os
import time
import face_recognition
import numpy as np
import pickle
from pathlib import Path
import argparse

DATASET_DIR = Path("dataset")
ENCODINGS_DIR = Path("encodings")
ENCODINGS_PATH = ENCODINGS_DIR / "faces.pkl"

POSES = [
    ("Look straight ahead", 5),
    ("Turn your head LEFT", 5),
    ("Turn your head RIGHT", 5),
    ("Look UP", 5),
    ("Look DOWN", 5),
    ("Smile naturally", 5)
]

def ensure_dirs():
    DATASET_DIR.mkdir(exist_ok=True)
    ENCODINGS_DIR.mkdir(exist_ok=True)

def enroll(name, camera_index=0):
    ensure_dirs()
    person_dir = DATASET_DIR / name
    person_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("❌ Cannot access camera.")
        return

    print(f"[Enroll] Starting guided capture for {name}")
    print("Follow the on-screen instructions...")

    total_captured = 0

    for instruction, captures in POSES:
        print(f"\n👉 {instruction}")
        time.sleep(2)  # short pause before starting
        count = 0
        start_time = time.time()

        while count < captures:
            ret, frame = cap.read()
            if not ret:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = face_recognition.face_locations(rgb)

            for (top, right, bottom, left) in faces:
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

            # display current instruction
            cv2.putText(frame, instruction, (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(frame, f"Captured {count+1}/{captures}", (30, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 255, 0), 2)
            cv2.imshow("Guided Enroll (press q to quit)", frame)

            # capture only if one clear face
            if len(faces) == 1:
                top, right, bottom, left = faces[0]
                face_img = frame[top:bottom, left:right]
                if face_img.size > 0:
                    filename = person_dir / f"{instruction.replace(' ', '_').lower()}_{count+1}.jpg"
                    cv2.imwrite(str(filename), face_img)
                    count += 1
                    total_captured += 1
                    time.sleep(0.8)  # wait a bit between captures

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("❗ Enrollment interrupted by user.")
                cap.release()
                cv2.destroyAllWindows()
                return

        print(f"✅ Captured {captures} images for: {instruction}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[Enroll] Finished capturing {total_captured} images for {name} in {person_dir}")

def train():
    ensure_dirs()
    known_encodings = []
    known_names = []

    for person_name in os.listdir(DATASET_DIR):
        person_dir = DATASET_DIR / person_name
        if not person_dir.is_dir():
            continue
        print(f"[Train] Processing {person_name}")

        for img_file in os.listdir(person_dir):
            path = person_dir / img_file
            image = face_recognition.load_image_file(path)
            encs = face_recognition.face_encodings(image)
            if len(encs) > 0:
                known_encodings.append(encs[0])
                known_names.append(person_name)

    data = {"encodings": known_encodings, "names": known_names}
    with open(ENCODINGS_PATH, "wb") as f:
        pickle.dump(data, f)

    print(f"[Train] Trained on {len(known_names)} faces. Saved encodings to {ENCODINGS_PATH}")

def recognize(camera_index=0, tolerance=0.45):
    ensure_dirs()
    if not ENCODINGS_PATH.exists():
        print("❌ Run 'train' first before recognition.")
        return

    with open(ENCODINGS_PATH, "rb") as f:
        data = pickle.load(f)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("❌ Cannot access camera.")
        return

    print("[Recognize] Starting camera. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb)
        encs = face_recognition.face_encodings(rgb, boxes)

        for (top, right, bottom, left), enc in zip(boxes, encs):
            matches = face_recognition.compare_faces(data["encodings"], enc, tolerance=tolerance)
            name = "Unknown"

            if True in matches:
                idx = np.argmin(face_recognition.face_distance(data["encodings"], enc))
                name = data["names"][idx]

            cv2.rectangle(frame, (left, top), (right, bottom), (0,255,0), 2)
            cv2.putText(frame, name, (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        cv2.imshow("Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def main():

    parser = argparse.ArgumentParser(description="Guided Face Recognition System")

    parser.add_argument("--name", help="Person's name")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=0.45)
    args = parser.parse_args()
    command = input("Enter command (enroll/train/recognize): ")
    if command == "enroll":
        name=input("Enter name for enrollment: ")
        enroll(name, args.camera)
    elif command == "train":
        train()
    elif command == "recognize":
        recognize(args.camera, args.tolerance)

if __name__ == "__main__":
    main()
