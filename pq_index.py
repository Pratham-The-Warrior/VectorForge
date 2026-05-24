# pyrefly: ignore [missing-import]
import numpy as np
import pickle
import os
import sys

# Ensure local imports resolve cleanly in all runtime contexts
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from distance import pairwise_distances_sq
from kmeans import KMeans

class ProductQuantizer:
    """
    In-memory Product Quantization (PQ) Index for high-scale nearest neighbor search.
    
    Product Quantization (PQ) is a lossy compression framework that divides high-dimensional 
    vectors into multiple lower-dimensional subspaces. It fits an independent codebook (K-means) 
    for each subspace to learn localized clusters. 
    
    Each database vector is compressed into a compact 'code' representing its closest centroid 
    index per subspace. For instance:
      - Raw 768-D float32 vector = 3,072 bytes.
      - Dividing into M=8 subspaces with K=256 centroids results in 8 uint8 indices = 8 bytes.
      - Achieves a massive 384x memory reduction!
      
    Retrieval is executed via Asymmetric Distance Computation (ADC):
      - Keeps the query vector in its full floating-point precision.
      - Precomputes distances from each query subvector to all codebook centroids in that subspace.
      - Uses rapid lookup tables to approximate database vector distances with basic additions.
    """
    def __init__(self, d_vector: int = 768, n_subspaces: int = 8, n_clusters: int = 256, random_state: int = 42):
        if d_vector % n_subspaces != 0:
            raise ValueError(f"Vector dimension {d_vector} must be divisible by subspaces {n_subspaces}")
            
        self.d_vector = d_vector
        self.n_subspaces = n_subspaces
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.d_subspace = d_vector // n_subspaces
        
        # Registry for trained codebooks. Shape: (n_subspaces, n_clusters, d_subspace)
        self.codebooks = None
        self.is_trained = False
        
    def fit(self, X: np.ndarray, max_iter: int = 20, tol: float = 1e-3, verbose: bool = False) -> 'ProductQuantizer':
        """
        Trains independent K-means codebooks for each subspace.
        """
        N, D = X.shape
        if D != self.d_vector:
            raise ValueError(f"Expected input vectors to have dimension {self.d_vector}, got {D}")
            
        if verbose:
            print(f"Training PQ index with {self.n_subspaces} subspaces on {N} samples...")
            
        self.codebooks = np.empty((self.n_subspaces, self.n_clusters, self.d_subspace), dtype=X.dtype)
        
        for m in range(self.n_subspaces):
            if verbose:
                print(f"  Training subspace {m+1}/{self.n_subspaces}...")
            
            # Slice feature dimension block for the m-th subspace
            X_m = X[:, m * self.d_subspace : (m + 1) * self.d_subspace]
            
            # Fit local centroids
            kmeans = KMeans(
                n_clusters=self.n_clusters, 
                max_iter=max_iter, 
                tol=tol, 
                random_state=self.random_state + m
            )
            kmeans.fit(X_m)
            self.codebooks[m] = kmeans.centroids
            
        self.is_trained = True
        return self

    def encode(self, X: np.ndarray) -> np.ndarray:
        """
        Compresses high-dimensional float vectors into compact uint8 codes.
        
        Input shape:  (N, D)
        Output shape: (N, M) of dtype uint8
        """
        if not self.is_trained:
            raise ValueError("Index must be trained before encoding vectors.")
            
        N, D = X.shape
        if D != self.d_vector:
            raise ValueError(f"Expected input vectors to have dimension {self.d_vector}, got {D}")
            
        codes = np.empty((N, self.n_subspaces), dtype=np.uint8)
        
        for m in range(self.n_subspaces):
            X_m = X[:, m * self.d_subspace : (m + 1) * self.d_subspace]
            # Match each subvector block to its nearest centroid index in the codebook
            dists = pairwise_distances_sq(X_m, self.codebooks[m])
            codes[:, m] = np.argmin(dists, axis=1)
            
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """
        Reconstructs the approximate original float vectors from compressed PQ codes.
        
        Input shape:  (N, M) of dtype uint8
        Output shape: (N, D) of float32
        """
        if not self.is_trained:
            raise ValueError("Index must be trained before decoding.")
            
        N, M = codes.shape
        if M != self.n_subspaces:
            raise ValueError(f"Expected code shape second dimension to be {self.n_subspaces}, got {M}")
            
        X_recon = np.empty((N, self.d_vector), dtype=self.codebooks.dtype)
        
        # Map indices back to coordinate space by retrieving local codebook centroids
        for m in range(self.n_subspaces):
            X_recon[:, m * self.d_subspace : (m + 1) * self.d_subspace] = self.codebooks[m, codes[:, m]]
            
        return X_recon

    def search(self, queries: np.ndarray, db_codes: np.ndarray, k: int = 10):
        """
        Performs Asymmetric Distance Computation (ADC) search.
        
        This search keeps the query vector in its full floating-point precision, 
        yielding higher accuracy than Symmetric Distance Computation (where both 
        database items and query are quantized).
        
        Parameters:
            queries: np.ndarray of shape (n_queries, D) or (D,)
            db_codes: np.ndarray of shape (N, M) containing uint8 PQ codes.
            k: Number of nearest neighbors to retrieve.
            
        Returns:
            sorted_distances: np.ndarray of shape (n_queries, k)
            sorted_indices: np.ndarray of shape (n_queries, k)
        """
        if not self.is_trained:
            raise ValueError("Index must be trained before search.")
            
        if queries.ndim == 1:
            queries = queries[np.newaxis, :]
            
        n_queries, D = queries.shape
        if D != self.d_vector:
            raise ValueError(f"Expected query vectors to have dimension {self.d_vector}, got {D}")
            
        N, M = db_codes.shape
        if M != self.n_subspaces:
            raise ValueError(f"Expected database codes second dimension to be {self.n_subspaces}, got {M}")
            
        # Step 1: Precompute query-to-centroid distance lookup tables (LUT).
        # lut shape: (n_queries, M, n_clusters)
        lut = np.empty((n_queries, self.n_subspaces, self.n_clusters), dtype=queries.dtype)
        for m in range(self.n_subspaces):
            q_m = queries[:, m * self.d_subspace : (m + 1) * self.d_subspace]
            lut[:, m, :] = pairwise_distances_sq(q_m, self.codebooks[m])
            
        # Step 2: Accumulate distances using fast vectorized advanced indexing.
        # This operates at pure C-speed inside NumPy, avoiding slow Python loops.
        # `lut[:, m, db_codes[:, m]]` retrieves elements matching indices in `db_codes[:, m]`
        # to produce a query-to-database-entry component block of shape (n_queries, N).
        distances = np.zeros((n_queries, N), dtype=queries.dtype)
        for m in range(self.n_subspaces):
            distances += lut[:, m, db_codes[:, m]]
            
        # Square root yields standard Euclidean L2 distances
        distances = np.sqrt(distances)
        
        # Step 3: Retrieve top-k nearest neighbors via partition sorting.
        # `np.argpartition` fetches the k smallest elements in O(N) time,
        # which is substantially faster than sorting all N items (O(N log N)).
        k = min(k, N)
        topk_indices = np.argpartition(distances, k, axis=1)[:, :k]
        
        # Sort ONLY the top-k subset to return candidates in perfect ascending order
        row_indices = np.arange(n_queries)[:, np.newaxis]
        topk_distances = distances[row_indices, topk_indices]
        sort_order = np.argsort(topk_distances, axis=1)
        
        sorted_indices = topk_indices[row_indices, sort_order]
        sorted_distances = topk_distances[row_indices, sort_order]
        
        return sorted_distances, sorted_indices

    def save(self, filepath: str):
        """Saves the quantizer parameters and codebooks to disk."""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'd_vector': self.d_vector,
                'n_subspaces': self.n_subspaces,
                'n_clusters': self.n_clusters,
                'random_state': self.random_state,
                'codebooks': self.codebooks,
                'is_trained': self.is_trained
            }, f)

    @classmethod
    def load(cls, filepath: str) -> 'ProductQuantizer':
        """Loads a pre-trained quantizer from disk."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        pq = cls(
            d_vector=data['d_vector'],
            n_subspaces=data['n_subspaces'],
            n_clusters=data['n_clusters'],
            random_state=data['random_state']
        )
        pq.codebooks = data['codebooks']
        pq.is_trained = data['is_trained']
        return pq
