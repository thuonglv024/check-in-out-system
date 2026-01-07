"""
Real-time face recognition attendance system (OpenCV version).
Standalone script without Streamlit.
"""
import sys
import os
import cv2
import numpy as np
import faiss
import torch
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.face_models import load_mtcnn, load_facenet
from utils.attendance_utils import log_attendance


def recognize_face(frame, mtcnn, facenet, index, names, threshold=0.6):
    """
    Recognize face in frame.
    
    Args:
        frame: BGR image from webcam
        mtcnn: MTCNN model
        facenet: FaceNet model
        index: FAISS index
        names: Array of names
        threshold: Recognition threshold
        
    Returns:
        tuple: (name, confidence_score)
    """
    # Convert to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Detect face
    face = mtcnn(rgb)
    
    if face is None:
        return None, 0.0
    
    # Get embedding
    face = face.unsqueeze(0)
    
    with torch.no_grad():
        embedding = facenet(face).cpu().numpy()
    
    # Normalize for cosine similarity
    faiss.normalize_L2(embedding)
    
    # Search in index
    distances, indices = index.search(embedding, 1)
    
    # Convert L2 distance to similarity score
    similarity = 1 - (distances[0][0] ** 2 / 4)
    
    if similarity > threshold:
        return names[indices[0][0]], similarity
    else:
        return "Unknown", similarity


def main():
    """Run real-time attendance system."""
    print("=" * 60)
    print("Real-Time Face Recognition Attendance System")
    print("=" * 60)
    
    # Check if FAISS index exists
    if not os.path.exists("faiss_index/face.index"):
        print("\n❌ FAISS index not found!")
        print("   Please run the following commands first:")
        print("   1. python scripts/vectorize_faceset.py")
        print("   2. python scripts/build_faiss_index.py")
        sys.exit(1)
    
    # Load models
    print("\nLoading models...")
    mtcnn = load_mtcnn(device="cpu")
    facenet = load_facenet(device="cpu")
    
    # Load FAISS index
    print("Loading FAISS index...")
    index = faiss.read_index("faiss_index/face.index")
    names = np.load("faiss_index/names.npy", allow_pickle=True)
    
    print(f"✅ Loaded {len(names)} registered people")
    print(f"   Names: {', '.join(names)}")
    
    # Open webcam
    print("\nOpening webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Error: Could not open webcam")
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("Press 'q' to quit, 'r' to reset attendance cache")
    print("=" * 60)
    
    # Attendance cache to prevent duplicate logging
    attendance_cache = {}
    last_recognized = {}
    cooldown_seconds = 5  # Minimum seconds between logging same person
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("❌ Error reading from webcam")
            break
        
        # Recognize face
        name, confidence = recognize_face(frame, mtcnn, facenet, index, names)
        
        # Display frame
        display_frame = frame.copy()
        
        if name is not None:
            # Determine status (IN/OUT toggle)
            current_time = datetime.now()
            
            # Check cooldown
            can_log = True
            if name in last_recognized:
                time_diff = (current_time - last_recognized[name]).total_seconds()
                if time_diff < cooldown_seconds:
                    can_log = False
            
            # Log attendance
            if name != "Unknown" and can_log:
                last_status = attendance_cache.get(name)
                status = "IN" if last_status != "IN" else "OUT"
                attendance_cache[name] = status
                last_recognized[name] = current_time
                
                log_attendance(name, status, confidence)
            
            # Draw on frame
            status = attendance_cache.get(name, "")
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            
            # Draw name and confidence
            text = f"{name}"
            if status:
                text += f" ({status})"
            
            cv2.putText(display_frame, text, (10, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            
            cv2.putText(display_frame, f"Confidence: {confidence:.2f}",
                       (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Draw rectangle around face area
            cv2.rectangle(display_frame, (10, 100), (630, 470), color, 3)
        else:
            cv2.putText(display_frame, "No face detected", (10, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
        
        # Display instructions
        cv2.putText(display_frame, "Press 'q' to quit", (10, display_frame.shape[0] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        cv2.imshow("Face Recognition Attendance", display_frame)
        
        # Handle key press
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\n👋 Exiting...")
            break
        elif key == ord('r'):
            attendance_cache.clear()
            last_recognized.clear()
            print("\n🔄 Attendance cache reset")
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n" + "=" * 60)
    print("✅ Session ended")
    print("=" * 60)


if __name__ == "__main__":
    main()
