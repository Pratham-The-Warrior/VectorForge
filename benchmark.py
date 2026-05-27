# pyrefly: ignore [missing-import]
import numpy as np
import time
import os
import sys

# Ensure local imports work reliably
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pq_index import ProductQuantizer

def generate_data(n_samples: int = 10000, n_queries: int = 100, d_vector: int = 768):
    """
    Generates synthetic high-dimensional vectors to model database catalogs.
    Vectors are L2-normalized to simulate typical cosine/L2 proximity search models.
    """
    print(f"Generating synthetic embeddings: {n_samples} items, {n_queries} queries, {d_vector}-dim...")
    rng = np.random.default_rng(42)
    
    # Database set
    X = rng.normal(size=(n_samples, d_vector)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    
    # Query set
    queries = rng.normal(size=(n_queries, d_vector)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    
    return X, queries

def exact_brute_force_search(queries: np.ndarray, X: np.ndarray, k: int = 10):
    """
    Computes exact, ground-truth nearest neighbors using brute-force vectorized L2 calculation.
    Serves as our baseline/golden standard.
    """
    start_time = time.perf_counter()
    
    # Pairwise L2 calculation via Gemm
    q_sq = np.sum(queries ** 2, axis=1, keepdims=True)
    x_sq = np.sum(X ** 2, axis=1)
    qx = np.dot(queries, X.T)
    dists = np.sqrt(np.clip(q_sq + x_sq - 2 * qx, 0, None))
    
    # Retrieve top k exact matches
    indices = np.argsort(dists, axis=1)[:, :k]
    sorted_dists = np.take_along_axis(dists, indices, axis=1)
    
    latency = (time.perf_counter() - start_time) * 1000 / len(queries)
    return sorted_dists, indices, latency

def compute_recall(pq_indices: np.ndarray, gt_indices: np.ndarray) -> float:
    """
    Computes the overlap ratio (Recall@k) between the approximated PQ search results 
    and exact ground truth indices.
    """
    recalls = []
    for pq_idx, gt_idx in zip(pq_indices, gt_indices):
        intersection = np.intersect1d(pq_idx, gt_idx)
        recalls.append(len(intersection) / len(gt_idx))
    return np.mean(recalls)

def run_benchmarks():
    print("=============================================================")
    print("       PRODUCT QUANTIZATION VECTOR INDEX BENCHMARK SUITE       ")
    print("=============================================================")
    
    # Benchmarking Setup Hyperparameters
    N = 10000          # 10k items
    Q = 100            # 100 queries
    D = 768            # 768 dimensions (3,072 bytes per float32 vector)
    M = 8              # 8 subspaces (quantizes to 8 bytes uint8)
    K = 256            # 256 codebook clusters per subspace
    TOP_K = 10
    
    # Generate data
    X, queries = generate_data(N, Q, D)
    
    # --- Exact L2 Brute Force Baseline ---
    print("\n[1/3] Running Brute Force Exact L2 Search Baseline...")
    gt_dists, gt_indices, bf_latency_ms = exact_brute_force_search(queries, X, k=TOP_K)
    bf_memory_mb = X.nbytes / (1024 * 1024)
    print(f"  Exact L2 average search latency: {bf_latency_ms:.3f} ms per query")
    print(f"  Memory footprint: {bf_memory_mb:.2f} MB")
    
    # --- Product Quantization Indexing ---
    print("\n[2/3] Building Custom Product Quantization Index...")
    pq = ProductQuantizer(d_vector=D, n_subspaces=M, n_clusters=K, random_state=42)
    
    # Index Training (Trains K-means for each subspace)
    start_train = time.perf_counter()
    pq.fit(X, max_iter=15, verbose=True)
    train_time = time.perf_counter() - start_train
    print(f"  Index training completed in {train_time:.2f} seconds")
    
    # Database Compression
    start_encode = time.perf_counter()
    db_codes = pq.encode(X)
    encode_time = time.perf_counter() - start_encode
    print(f"  Database compression completed in {encode_time:.3f} seconds")
    
    # Size metrics comparison
    pq_memory_mb = (db_codes.nbytes + pq.codebooks.nbytes) / (1024 * 1024)
    compression_ratio = X.nbytes / db_codes.nbytes
    print(f"  PQ Database Memory Footprint: {db_codes.nbytes / (1024*1024):.4f} MB (Codes only)")
    print(f"  PQ Total Memory Footprint (inc. Codebooks): {pq_memory_mb:.4f} MB")
    print(f"  Achieved Compression Ratio: {compression_ratio:.1f}x ({X.nbytes} bytes -> {db_codes.nbytes} bytes)")
    
    # --- Product Quantization Asymmetric Distance Search (ADC) ---
    print("\n[3/3] Running Asymmetric Distance Computation (ADC) Search...")
    start_search = time.perf_counter()
    pq_dists, pq_indices = pq.search(queries, db_codes, k=TOP_K)
    pq_latency_ms = (time.perf_counter() - start_search) * 1000 / Q
    print(f"  PQ ADC average search latency: {pq_latency_ms:.3f} ms per query")
    
    # Compute recall overlapping
    recall_at_1 = compute_recall(pq_indices[:, :1], gt_indices[:, :1])
    recall_at_k = compute_recall(pq_indices, gt_indices)
    
    # --- Output Summary ---
    print("\n=============================================================")
    print("                      BENCHMARK RESULTS                      ")
    print("=============================================================")
    print(f"{'Metric':<30} | {'Exact L2 (Float)':<18} | {'PQ ADC (uint8)':<18}")
    print("-" * 73)
    print(f"{'Average Latency (ms/query)':<30} | {bf_latency_ms:<18.3f} | {pq_latency_ms:<18.3f}")
    print(f"{'Memory Footprint (MB)':<30} | {bf_memory_mb:<18.2f} | {pq_memory_mb:<18.4f}")
    print(f"{'Index Build/Train Time':<30} | {'N/A (Instant)':<18} | {f'{train_time:.2f}s':<18}")
    print(f"{'Compression Ratio':<30} | {'1.0x (Baseline)':<18} | {f'{compression_ratio:.1f}x':<18}")
    print(f"{'Recall @ 1':<30} | {1.000:<18.3f} | {recall_at_1:<18.3f}")
    print(f"{f'Recall @ {TOP_K}':<30} | {1.000:<18.3f} | {recall_at_k:<18.3f}")
    print("=============================================================")
    
    # Persistence
    with open("benchmark_results.txt", "w") as f:
        f.write("PRODUCT QUANTIZATION VECTOR INDEX BENCHMARK RESULTS\n")
        f.write("=============================================================\n")
        f.write(f"Average Latency (Exact L2): {bf_latency_ms:.3f} ms/query\n")
        f.write(f"Average Latency (PQ ADC): {pq_latency_ms:.3f} ms/query\n")
        f.write(f"Memory Footprint (Exact L2): {bf_memory_mb:.2f} MB\n")
        f.write(f"Memory Footprint (PQ Total): {pq_memory_mb:.4f} MB\n")
        f.write(f"Index Build Time: {train_time:.2f}s\n")
        f.write(f"Compression Ratio: {compression_ratio:.1f}x\n")
        f.write(f"Recall@1: {recall_at_1:.4f}\n")
        f.write(f"Recall@{TOP_K}: {recall_at_k:.4f}\n")
        
    print("Saved benchmark results to benchmark_results.txt")
    
    # Try generating charts
    try:
        # pyrefly: ignore [missing-import]
        import matplotlib.pyplot as plt
        print("\nPlotting performance comparison...")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Latency Bar Chart
        ax1.bar(['Exact L2', 'PQ ADC'], [bf_latency_ms, pq_latency_ms], color=['#3498db', '#2ecc71'])
        ax1.set_ylabel('Latency (ms per query)')
        ax1.set_title('Query Latency Comparison (Lower is Better)')
        for i, v in enumerate([bf_latency_ms, pq_latency_ms]):
            ax1.text(i, v + 0.05 * max(bf_latency_ms, pq_latency_ms), f"{v:.3f} ms", ha='center', fontweight='bold')
            
        # Memory Bar Chart
        ax2.bar(['Exact L2', 'PQ Total'], [bf_memory_mb, pq_memory_mb], color=['#e74c3c', '#9b59b6'])
        ax2.set_ylabel('Memory Size (MB)')
        ax2.set_title('Memory Footprint Comparison (Lower is Better)')
        for i, v in enumerate([bf_memory_mb, pq_memory_mb]):
            ax2.text(i, v + 0.05 * max(bf_memory_mb, pq_memory_mb), f"{v:.2f} MB", ha='center', fontweight='bold')
            
        plt.tight_layout()
        plt.savefig("benchmark_comparison.png", dpi=150)
        print("Successfully saved benchmark plot to benchmark_comparison.png")
    except ImportError:
        print("\nMatplotlib not available. Skipping chart generation.")

if __name__ == "__main__":
    run_benchmarks()
