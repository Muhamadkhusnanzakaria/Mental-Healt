import os
import cv2
import mediapipe as mp
import pandas as pd
from tqdm import tqdm

# Inisialisasi MediaPipe FaceMesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True)

# Path ke folder dataset ekspresi
base_dir = "ekpresi"  # sesuaikan jika nama berbeda
labels = os.listdir(base_dir)

data = []
all_labels = []

for label in labels:
    folder_path = os.path.join(base_dir, label)
    if not os.path.isdir(folder_path):
        continue
    print(f"Memproses folder: {label}")
    for img_name in tqdm(os.listdir(folder_path)):
        if not img_name.endswith(".jpg"):
            continue
        img_path = os.path.join(folder_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(img_rgb)
        if result.multi_face_landmarks:
            landmarks = result.multi_face_landmarks[0]
            flat = []
            for lm in landmarks.landmark:
                flat.extend([lm.x, lm.y])
            data.append(flat)
            all_labels.append(label)

# Buat DataFrame dan simpan
df = pd.DataFrame(data)
df["label"] = all_labels
df.to_csv("landmark_dataset.csv", index=False)
print("✅ landmark_dataset.csv berhasil dibuat!")
