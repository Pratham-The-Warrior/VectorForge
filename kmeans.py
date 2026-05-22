# pyrefly: ignore [missing-import]
import numpy as np
from distance import pairwise_distances_sq

class KMeans:
    """
    An optimized, pure NumPy implementation of the K-means clustering algorithm.
    
    Includes:
      - K-means++ initialization to choose well-spaced starting centroids.
      - Vectorized update iterations using optimized matrix math.
      - Tolerance-based early stopping (checks if centroids moved past a threshold).
      - Dead cluster correction (reassigns empty clusters to the farthest outlier point).
    """
    def __init__(self, n_clusters: int = 256, max_iter: int = 100, tol: float = 1e-4, random_state: int = 42, init: str = 'k-means++'):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.init = init
        self.centroids = None
        
    def _initialize_centroids(self, X: np.ndarray) -> np.ndarray:
        """
        Initializes cluster centroids before starting optimization iterations.
        """
        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X.shape
        
        # Random Initialization: simple but prone to poor local minima
        if self.init == 'random':
            indices = rng.choice(n_samples, self.n_clusters, replace=False)
            return X[indices].copy()
            
        # K-means++ Initialization: mathematically selects starting points that are widely distributed
        elif self.init == 'k-means++':
            centroids = np.empty((self.n_clusters, n_features), dtype=X.dtype)
            
            # Start with a single centroid picked uniformly at random
            centroids[0] = X[rng.choice(n_samples)]
            
            # Select each subsequent centroid based on distance probabilities
            for k in range(1, self.n_clusters):
                # Calculate squared L2 distance of all points to existing centroids
                dists_sq = pairwise_distances_sq(X, centroids[:k])
                
                # Fetch closest existing centroid distance for each dataset vector
                min_dists_sq = np.min(dists_sq, axis=1)
                sum_dists_sq = np.sum(min_dists_sq)
                
                # Sample next centroid with probability proportional to its squared distance.
                # If all points coincide exactly with existing centroids, default to uniform probability.
                probs = (min_dists_sq / sum_dists_sq) if sum_dists_sq > 0 else (np.ones(n_samples) / n_samples)
                centroids[k] = X[rng.choice(n_samples, p=probs)]
                
            return centroids
        else:
            raise ValueError(f"Unknown initialization method: {self.init}")

    def fit(self, X: np.ndarray) -> 'KMeans':
        """
        Fits the cluster centroids to the dataset X over iterative updates.
        """
        n_samples, _ = X.shape
        
        # Safeguard: if dataset size is less than self.n_clusters, pad by duplicating samples.
        # This keeps the logic robust and prevents index-out-of-bounds during assignment.
        if n_samples < self.n_clusters:
            rng = np.random.default_rng(self.random_state)
            self.centroids = X[rng.choice(n_samples, self.n_clusters, replace=True)].copy()
            return self

        # Initialize the cluster centers
        self.centroids = self._initialize_centroids(X)
        
        # Optimization Loop
        for _ in range(self.max_iter):
            # Compute distance matrix of shape (n_samples, n_clusters)
            dists = pairwise_distances_sq(X, self.centroids)
            
            # Assign each point to its closest centroid
            labels = np.argmin(dists, axis=1)
            
            new_centroids = np.empty_like(self.centroids)
            for k in range(self.n_clusters):
                mask = (labels == k)
                if np.sum(mask) > 0:
                    # Update centroid to the average coordinate of its assigned points
                    new_centroids[k] = np.mean(X[mask], axis=0)
                else:
                    # Failsafe for Dead Clusters: if no points map to centroid k,
                    # reassign it to the data point currently furthest from any active centroid.
                    new_centroids[k] = X[np.argmax(np.min(dists, axis=1))]
            
            # Check convergence threshold
            shift = np.linalg.norm(new_centroids - self.centroids)
            self.centroids = new_centroids
            
            if shift < self.tol:
                break
                
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predicts closest centroid index for each vector in X.
        """
        dists = pairwise_distances_sq(X, self.centroids)
        return np.argmin(dists, axis=1)
