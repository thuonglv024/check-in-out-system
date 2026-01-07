"""
Build FAISS index from face embeddings database.
Run this after vectorize_faceset.py to create the searchable index.
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.faiss_utils import build_faiss_index


if __name__ == "__main__":
    FACE_DB_PATH = "data/face_db.npy"
    OUTPUT_DIR = "faiss_index"
    
    if not os.path.exists(FACE_DB_PATH):
        print("❌ Error: face_db.npy not found!")
        print("   Please run 'python scripts/vectorize_faceset.py' first.")
        sys.exit(1)
    
    print("=" * 50)
    print("Building FAISS Index")
    print("=" * 50)
    
    try:
        index, names = build_faiss_index(FACE_DB_PATH, OUTPUT_DIR)
        
        print("\n" + "=" * 50)
        print("✅ FAISS Index Built Successfully!")
        print("=" * 50)
        print(f"Registered people: {', '.join(names)}")
        
    except Exception as e:
        print(f"\n❌ Error building FAISS index: {e}")
        sys.exit(1)
