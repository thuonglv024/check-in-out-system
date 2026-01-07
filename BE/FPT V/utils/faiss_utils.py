"""
FAISS index utilities for efficient face similarity search.
"""
import os
import numpy as np
import faiss


def build_faiss_index(face_db_path, output_dir="faiss_index"):
    """
    Build FAISS index from face embeddings database.
    
    Args:
        face_db_path: Path to face_db.npy file
        output_dir: Directory to save index and names
        
    Returns:
        tuple: (index, names_array)
    """
    print(f"Loading face database from {face_db_path}...")
    face_db = np.load(face_db_path, allow_pickle=True).item()
    
    if not face_db:
        raise ValueError("Face database is empty! Run vectorize_faceset.py first.")
    
    # Extract names and embeddings
    names = list(face_db.keys())
    embeddings = np.array([face_db[name] for name in names], dtype='float32')
    
    print(f"Building FAISS index for {len(names)} people...")
    
    # Get embedding dimension
    dimension = embeddings.shape[1]
    
    # Create L2 normalized index for cosine similarity
    index = faiss.IndexFlatL2(dimension)
    
    # Normalize embeddings (for cosine similarity)
    faiss.normalize_L2(embeddings)
    
    # Add embeddings to index
    index.add(embeddings)
    
    # Save index and names
    os.makedirs(output_dir, exist_ok=True)
    index_path = os.path.join(output_dir, "face.index")
    names_path = os.path.join(output_dir, "names.npy")
    
    faiss.write_index(index, index_path)
    np.save(names_path, np.array(names))
    
    print(f"✅ FAISS index saved to {index_path}")
    print(f"✅ Names saved to {names_path}")
    print(f"   Total vectors: {index.ntotal}")
    print(f"   Dimension: {dimension}")
    
    return index, np.array(names)


def add_to_index(index_path, names_path, new_name, new_embedding):
    """
    Add a new face embedding to existing FAISS index.
    
    Args:
        index_path: Path to existing FAISS index
        names_path: Path to names array
        new_name: Name of the new person
        new_embedding: Face embedding vector
    """
    # Load existing index and names
    index = faiss.read_index(index_path)
    names = np.load(names_path, allow_pickle=True).tolist()
    
    # Normalize new embedding
    new_embedding = new_embedding.reshape(1, -1).astype('float32')
    faiss.normalize_L2(new_embedding)
    
    # Add to index
    index.add(new_embedding)
    names.append(new_name)
    
    # Save updated index and names
    faiss.write_index(index, index_path)
    np.save(names_path, np.array(names))
    
    print(f"✅ Added {new_name} to FAISS index")


def search_face(index, names, query_embedding, k=1, threshold=0.6):
    """
    Search for similar faces in FAISS index.
    
    Args:
        index: FAISS index
        names: Array of names corresponding to index
        query_embedding: Query face embedding
        k: Number of nearest neighbors to return
        threshold: Similarity threshold (higher = more similar)
        
    Returns:
        tuple: (name, similarity_score) or ("Unknown", score)
    """
    # Normalize query embedding
    query = query_embedding.reshape(1, -1).astype('float32')
    faiss.normalize_L2(query)
    
    # Search
    distances, indices = index.search(query, k)
    
    # Convert L2 distance to similarity score (0-1 range)
    # For normalized vectors: similarity = 1 - (distance^2 / 4)
    similarity = 1 - (distances[0][0] ** 2 / 4)
    
    if similarity > threshold:
        return names[indices[0][0]], similarity
    else:
        return "Unknown", similarity


if __name__ == "__main__":
    # Test FAISS index building
    if os.path.exists("data/face_db.npy"):
        build_faiss_index("data/face_db.npy")
    else:
        print("❌ face_db.npy not found. Run vectorize_faceset.py first.")
