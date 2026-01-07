import sys
import os
import cv2
import numpy as np
import torch

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.face_models import load_mtcnn, load_facenet

# ======================
# CONFIG
# ======================
DEVICE = "cpu"
DATASET_DIR = "dataset"
OUTPUT_FILE = "data/face_db.npy"

# ======================
# LOAD MODELS
# ======================
mtcnn = load_mtcnn(device=DEVICE)
facenet = load_facenet(device=DEVICE)

face_db = {}

# ======================
# PROCESS FACESET
# ======================
for person_name in os.listdir(DATASET_DIR):
    person_path = os.path.join(DATASET_DIR, person_name)

    if not os.path.isdir(person_path):
        continue

    print(f"Processing: {person_name}")
    embeddings = []

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        face = mtcnn(rgb)

        if face is None:
            print(f"  ❌ No face detected in {img_name}")
            continue

        face = face.unsqueeze(0)

        with torch.no_grad():
            emb = facenet(face)

        embeddings.append(emb.squeeze().cpu().numpy())

    if embeddings:
        face_db[person_name] = np.mean(embeddings, axis=0)
        print(f"  ✅ Stored {len(embeddings)} images")

# ======================
# SAVE VECTORS
# ======================
os.makedirs("data", exist_ok=True)
np.save(OUTPUT_FILE, face_db)

print("\n✅ Face embeddings saved to:", OUTPUT_FILE)
