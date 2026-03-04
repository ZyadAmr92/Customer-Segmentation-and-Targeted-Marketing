import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from src.data_processing import generate_customer_data, preprocess_data
from src.utils import find_optimal_eps, cluster_stability_analysis

def optimize_dbscan():
    print("--- Running DBSCAN Optimization (Mod 1 & 2) ---")
    
    # 1. Generate and preprocess data
    raw_data = generate_customer_data()
    scaled_data, _ = preprocess_data(raw_data)
    
    # 2. Find Optimal EPS (Mod 1)
    # We use min_samples = 2 * n_features as a common heuristic
    n_features = scaled_data.shape[1]
    min_samples = 2 * n_features
    
    optimal_eps = find_optimal_eps(scaled_data, k=min_samples)
    
    # 3. Train DBSCAN with optimized parameters
    print(f"\nTraining DBSCAN with optimized parameters: eps={optimal_eps:.4f}, min_samples={min_samples}")
    dbscan_model = DBSCAN(eps=optimal_eps, min_samples=min_samples)
    labels = dbscan_model.fit_predict(scaled_data)
    
    # 4. Evaluate DBSCAN
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    
    print(f"DBSCAN Results:")
    print(f"  Number of Clusters: {n_clusters}")
    print(f"  Number of Noise Points: {n_noise} ({n_noise/len(labels)*100:.2f}%)")
    
    # Calculate Silhouette Score only on non-noise points
    if n_clusters > 1 and len(labels) > n_noise:
        score = silhouette_score(scaled_data[labels != -1], labels[labels != -1])
        print(f"  Silhouette Score (Non-Noise): {score:.4f}")
    else:
        print("  Silhouette Score: N/A (Too few clusters or too much noise)")
        
    # 5. Cluster Stability Analysis (Mod 2)
    print("\n--- Running Cluster Stability Analysis (Mod 2) ---")
    stability_results = cluster_stability_analysis(
        scaled_data, 
        DBSCAN, 
        n_runs=50, # Reduced runs for faster execution
        eps=optimal_eps, 
        min_samples=min_samples
    )
    
    print(f"\nDBSCAN Stability Results (50 Runs):")
    print(f"  Mean Adjusted Rand Index (ARI): {stability_results['mean_ari']:.4f}")
    print(f"  Standard Deviation of ARI: {stability_results['std_ari']:.4f}")
    
    print("\n--- DBSCAN Optimization Complete ---")

if __name__ == '__main__':
    optimize_dbscan()
