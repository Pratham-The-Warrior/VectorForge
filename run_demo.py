# pyrefly: ignore [missing-import]
import numpy as np
import sys
import os

# Set path configuration to make sure we can import local modules easily
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pq_index import ProductQuantizer

def create_product_catalog():
    """
    Generates a realistic database of product titles categorized into distinct clusters,
    with synthetic 768-D embeddings centered around category vectors.
    """
    products = [
        # --- Category 1: Electronics ---
        "Apple iPhone 15 Pro Max (256GB, Titanium)",
        "Samsung Galaxy S24 Ultra (512GB, Titanium Gray)",
        "Sony WH-1000XM5 Wireless Noise-Cancelling Headphones",
        "Apple MacBook Pro 14-inch (M3 Max, 36GB Unified Memory, 1TB SSD)",
        "Dell XPS 15 9530 Laptop (Intel Core i9, 32GB RAM, 1TB SSD)",
        "Nintendo Switch OLED Model - Neon Blue/Neon Red",
        "Sony PlayStation 5 Console (Slim Edition)",
        "Bose QuietComfort Ultra Wireless Earbuds",
        "Kindle Paperwhite (16 GB) - 6.8\" Display with Adjustable Warm Light",
        "iPad Pro 12.9-inch (M2, Wi-Fi, 256GB) - Space Gray",
        
        # --- Category 2: Apparel & Fashion ---
        "Levi's Men's 511 Slim Fit Jeans",
        "Nike Men's Air Max 270 Running Shoes",
        "Adidas Originals Women's Stan Smith Sneakers",
        "Patagonia Torrentshell 3L Rain Jacket",
        "Ray-Ban Classic Wayfarer Sunglasses",
        "The North Face Borealis School Laptop Backpack",
        "Casio G-Shock Classic Analog-Digital Sport Watch",
        "Under Armour Men's Tech 2.0 Short-Sleeve T-Shirt",
        
        # --- Category 3: Home & Kitchen ---
        "Instant Pot Duo Plus 9-in-1 Electric Pressure Cooker (6 Quart)",
        "Keurig K-Elite Single Serve K-Cup Pod Coffee Maker",
        "Dyson V15 Detect Cordless Vacuum Cleaner",
        "iRobot Roomba j7+ Self-Emptying Robot Vacuum",
        "KitchenAid Artisan Series 5-Quart Stand Mixer",
        "Philips Sonicare ProtectiveClean 5100 Electric Toothbrush",
        "Hydro Flask Wide Mouth Straw Lid Water Bottle (32 oz)",
        "Ring Video Doorbell Plus (Head-to-Toe Video, Motion Detection)",
        
        # --- Category 4: Books & Fitness ---
        "Atomic Habits by James Clear (Hardcover)",
        "The Creative Act: A Way of Being by Rick Rubin",
        "Fitbit Charge 6 Fitness & Health Tracker",
        "Bowflex SelectTech 552 Adjustable Dumbbells (Pair)",
        "Theragun Prime Smart Percussive Therapy Device"
    ]
    
    # Generate synthetic category-clustered embeddings.
    # Realistic search databases usually exhibit clustering characteristics.
    rng = np.random.default_rng(42)
    D = 768
    X = np.empty((len(products), D), dtype=np.float32)
    
    # Define distinct mean points for each of our 4 categories
    categories = [
        (0, 10, rng.normal(1.5, 0.5, D)),   # Electronics cluster base
        (10, 18, rng.normal(-1.5, 0.5, D)), # Apparel cluster base
        (18, 26, rng.normal(0.5, 1.2, D)),  # Home/Kitchen cluster base
        (26, 31, rng.normal(-0.5, 1.2, D))  # Books/Fitness cluster base
    ]
    
    # Synthesize structured vectors around category cluster centers
    for start, end, center in categories:
        for idx in range(start, end):
            # Mix category center with randomized standard normal noise
            embedding = center + rng.normal(0.0, 0.2, D)
            # L2-normalize to unit length
            X[idx] = embedding / np.linalg.norm(embedding)
            
    return products, X

def show_interactive_demo():
    print("=============================================================")
    print("      PRODUCT QUANTIZATION SIMILARITY SEARCH ENGINE DEMO      ")
    print("=============================================================")
    print("This demo compresses high-dimensional product embeddings")
    print("into compact 8-byte codes and runs near-instant lookup search.")
    print("-------------------------------------------------------------")
    
    # Create sample data
    products, X = create_product_catalog()
    N = len(products)
    D = 768
    M = 8
    K = 16 # Use a small number of clusters (16) since catalog dataset is tiny
    
    # Initialize and fit the Product Quantizer
    print(f"Building PQ Index on sample product catalog with {N} items...")
    pq = ProductQuantizer(d_vector=D, n_subspaces=M, n_clusters=K, random_state=42)
    pq.fit(X, max_iter=20)
    db_codes = pq.encode(X)
    
    print("\nCatalog compressed successfully!")
    print(f"Original Float Vectors memory footprint: {X.nbytes} bytes")
    print(f"Compressed PQ Codes memory footprint:   {db_codes.nbytes} bytes")
    print(f"Compression savings: {X.nbytes / db_codes.nbytes:.1f}x compression\n")
    
    # Print out example items and their quantized 8-byte representations
    print("Sample items in database and their compressed 8-byte uint8 PQ Codes:")
    print("-" * 75)
    for idx in [0, 10, 18, 26]:
        print(f"Product:  {products[idx][:50]}...")
        print(f"PQ Code:  {db_codes[idx]} (hex: {[hex(c) for c in db_codes[idx]]})")
        print("-" * 75)
        
    print("\nStarting search query simulation...")
    # Formulate noisy search queries modeled after our database entries
    rng = np.random.default_rng(99)
    
    # Case 1: Search query closely resembling an Apple iPhone
    iphone_query = X[0] + rng.normal(0.0, 0.1, D)
    iphone_query /= np.linalg.norm(iphone_query)
    
    # Case 2: Search query closely resembling a kitchen appliance (Stand Mixer)
    kitchen_query = X[22] + rng.normal(0.0, 0.1, D)
    kitchen_query /= np.linalg.norm(kitchen_query)
    
    queries = [
        ("Query: Apple iPhone 15 Pro Max (simulated)", iphone_query),
        ("Query: KitchenAid Artisan Stand Mixer (simulated)", kitchen_query)
    ]
    
    # Perform ADC Search for each query and display the nearest neighbors
    for name, q_vec in queries:
        print(f"\nRunning ADC Search for: '{name}'")
        distances, indices = pq.search(q_vec, db_codes, k=3)
        
        print("Top 3 Nearest Neighbors retrieved via PQ:")
        for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), 1):
            print(f"  Rank {rank}: {products[idx]:<65} (Approximated L2 Dist: {dist:.4f})")
            
    print("\n=============================================================")
    print("Interactive search demo complete!")
    print("=============================================================")

if __name__ == "__main__":
    show_interactive_demo()
