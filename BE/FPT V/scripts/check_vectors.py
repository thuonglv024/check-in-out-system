"""
Check and display face embeddings from the database.
"""
import sys
import os
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def check_face_db():
    """Display information about the face database."""
    db_path = "data/face_db.npy"
    
    if not os.path.exists(db_path):
        print("❌ face_db.npy not found!")
        print("   Run 'python scripts/vectorize_faceset.py' first.")
        return
    
    print("=" * 60)
    print("Face Embeddings Database")
    print("=" * 60)
    
    face_db = np.load(db_path, allow_pickle=True).item()
    
    if not face_db:
        print("❌ Database is empty!")
        return
    
    print(f"\n📊 Total people registered: {len(face_db)}")
    
    # Get embedding dimension from first entry
    first_embedding = next(iter(face_db.values()))
    print(f"📐 Embedding dimension: {len(first_embedding)}")
    
    print("\n👥 Registered People:")
    print("-" * 60)
    
    for i, (name, embedding) in enumerate(face_db.items(), 1):
        emb_norm = np.linalg.norm(embedding)
        emb_mean = np.mean(embedding)
        emb_std = np.std(embedding)
        
        print(f"{i}. {name}")
        print(f"   Norm: {emb_norm:.4f} | Mean: {emb_mean:.4f} | Std: {emb_std:.4f}")
    
    print("\n" + "=" * 60)


def check_faiss_index():
    """Display information about the FAISS index."""
    import faiss
    
    index_path = "faiss_index/face.index"
    names_path = "faiss_index/names.npy"
    
    if not os.path.exists(index_path):
        print("\n❌ FAISS index not found!")
        print("   Run 'python scripts/build_faiss_index.py' first.")
        return
    
    print("\n" + "=" * 60)
    print("FAISS Index Information")
    print("=" * 60)
    
    index = faiss.read_index(index_path)
    names = np.load(names_path, allow_pickle=True)
    
    print(f"\n📊 Total vectors in index: {index.ntotal}")
    print(f"📐 Vector dimension: {index.d}")
    print(f"👥 Registered names: {len(names)}")
    
    print("\n📝 Names in index:")
    print("-" * 60)
    for i, name in enumerate(names, 1):
        print(f"{i}. {name}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    check_face_db()
    
    try:
        check_faiss_index()
    except ImportError:
        print("\n⚠️  FAISS not installed, skipping index check")
    
    print("\n✅ Verification complete!")
