# pyrefly: ignore [missing-import]
import numpy as np

def pairwise_distances_sq(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise squared Euclidean distances between two sets of vectors.
    
    Instead of a naive broadcasting approach like `X[:, None] - Y`, which generates 
    a massive intermediate 3D array of shape (N, K, D) and frequently causes 
    Out-Of-Memory (OOM) failures on large datasets, this function utilizes 
    the algebraic expansion:
    
        ||x - y||^2 = ||x||^2 + ||y||^2 - 2 * <x, y>
        
    This reduces the distance calculation to a highly optimized BLAS dot-product 
    (gemm), resulting in massive speedups and minimal memory allocations.
    
    Parameters:
        X: np.ndarray of shape (N, D) - Dataset vectors.
        Y: np.ndarray of shape (K, D) - Comparison vectors (e.g. centroids).
        
    Returns:
        dists: np.ndarray of shape (N, K) containing squared L2 distances.
    """
    # ||x||^2: Row-wise squared norms of X. Shape: (N, 1)
    x_sq = np.sum(X ** 2, axis=1, keepdims=True)
    
    # ||y||^2: Row-wise squared norms of Y. Shape: (K,)
    y_sq = np.sum(Y ** 2, axis=1)
    
    # <x, y>: Dot product of all pairs. Shape: (N, K)
    xy = np.dot(X, Y.T)
    
    # ||x||^2 + ||y||^2 - 2 * <x, y>
    # np.clip is critical to eliminate tiny negative numbers caused by float32 rounding errors
    return np.clip(x_sq + y_sq - 2 * xy, 0, None)
