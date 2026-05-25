# pyrefly: ignore [missing-import]
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from kmeans import KMeans
from pq_index import ProductQuantizer

def test_kmeans():
    print("[RUNNING] test_kmeans")
    rng = np.random.default_rng(42)
    
    # Ground truth cluster centers
    c1, c2, c3 = np.array([0., 0.]), np.array([10., 10.]), np.array([-10., -10.])
    X = np.vstack([
        rng.normal(c1, 0.5, (30, 2)),
        rng.normal(c2, 0.5, (35, 2)),
        rng.normal(c3, 0.5, (35, 2))
    ])
    
    kmeans = KMeans(n_clusters=3, max_iter=50, tol=1e-5, random_state=42)
    kmeans.fit(X)
    
    # Match centers ignoring order
    sorted_centroids = kmeans.centroids[np.argsort(np.sum(kmeans.centroids, axis=1))]
    assert np.allclose(sorted_centroids[0], c3, atol=1.0)
    assert np.allclose(sorted_centroids[1], c1, atol=1.0)
    assert np.allclose(sorted_centroids[2], c2, atol=1.0)
    print("[PASSED] test_kmeans")

def test_pq_pipeline():
    print("[RUNNING] test_pq_pipeline")
    N, D, M, K = 1000, 768, 8, 256
    
    rng = np.random.default_rng(42)
    X = rng.normal(size=(N, D)).astype(np.float32)
    
    # Train index
    pq = ProductQuantizer(d_vector=D, n_subspaces=M, n_clusters=K, random_state=42)
    pq.fit(X, max_iter=5)
    assert pq.is_trained
    assert pq.codebooks.shape == (M, K, D // M)
    
    # Encode & Decode pipeline
    codes = pq.encode(X)
    assert codes.shape == (N, M)
    assert codes.dtype == np.uint8
    
    X_recon = pq.decode(codes)
    assert X_recon.shape == (N, D)
    reconstruction_err = np.mean((X - X_recon) ** 2)
    assert reconstruction_err < 1.0  # basic bound check for Gaussian normalized variance
    
    # ADC search check
    queries = rng.normal(size=(5, D)).astype(np.float32)
    dists, indices = pq.search(queries, codes, k=5)
    assert dists.shape == (5, 5)
    assert indices.shape == (5, 5)
    
    # Model persistence check
    temp_file = "test_pq_model_temp.pkl"
    try:
        pq.save(temp_file)
        pq_loaded = ProductQuantizer.load(temp_file)
        
        assert pq_loaded.d_vector == pq.d_vector
        assert pq_loaded.n_subspaces == pq.n_subspaces
        assert pq_loaded.n_clusters == pq.n_clusters
        assert np.allclose(pq_loaded.codebooks, pq.codebooks)
    finally:
        if os.path.exists(temp_file):
            os.remove(temp_file)
            
    print("[PASSED] test_pq_pipeline")

if __name__ == "__main__":
    test_kmeans()
    test_pq_pipeline()
    print("\n[SUCCESS] All custom PQ index tests passed successfully!")
