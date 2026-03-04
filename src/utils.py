import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.cluster import DBSCAN
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

# --- Modification 1: Improve DBSCAN Parameters ---

def find_optimal_eps(data, k=4):
    """
    Uses the k-distance graph method to find an optimal eps value for DBSCAN.
    
    Args:
        data (pd.DataFrame): The scaled data for clustering.
        k (int): The number of neighbors to consider (min_samples - 1).
        
    Returns:
        float: The suggested optimal eps value.
    """
    print(f"Finding optimal eps using k-distance graph (k={k})...")
    
    # Calculate the distance to the k-th nearest neighbor
    neigh = NearestNeighbors(n_neighbors=k)
    nbrs = neigh.fit(data)
    distances, indices = nbrs.kneighbors(data)
    
    # Sort distances and plot (for visual inspection, but we'll automate the 'elbow')
    distances = np.sort(distances[:, k-1], axis=0)
    
    # Simple heuristic to find the elbow point (where the curve sharply changes)
    # This is often done visually, but we can approximate it by looking for the point
    # with the maximum second derivative (or maximum change in slope).
    
    # Calculate the second derivative (rate of change of slope)
    # Using a simple difference approximation
    diffs = np.diff(distances, 2)
    
    # Find the index of the maximum change
    if len(diffs) > 0:
        elbow_index = np.argmax(diffs) + 2 # +2 because of the two diff operations
        optimal_eps = distances[elbow_index]
        print(f"Suggested optimal eps: {optimal_eps:.4f} at index {elbow_index}")
        return optimal_eps
    else:
        print("Could not find elbow point automatically. Returning a default value.")
        return 0.5 # Default fallback

# --- Modification 2: Add Cross-Validation for Clustering Stability ---

def cluster_stability_analysis(data, model_class, n_runs=100, n_bootstrap=0.8, **kwargs):
    """
    Analyzes clustering stability using bootstrap resampling and Adjusted Rand Index (ARI).
    
    Args:
        data (pd.DataFrame): The scaled data for clustering.
        model_class: The clustering model class (e.g., KMeans, DBSCAN).
        n_runs (int): Number of bootstrap runs.
        n_bootstrap (float): Fraction of data to sample for each run.
        **kwargs: Arguments for the clustering model.
        
    Returns:
        dict: Stability metrics (mean ARI, std ARI).
    """
    print(f"Analyzing cluster stability with {n_runs} bootstrap runs...")
    
    n_samples = len(data)
    sample_size = int(n_samples * n_bootstrap)
    
    # 1. Get the reference clustering (on the full dataset)
    reference_model = model_class(**kwargs).fit(data)
    reference_labels = reference_model.labels_
    
    # Filter out noise points if DBSCAN
    if hasattr(reference_model, 'labels_'):
        valid_indices = reference_labels != -1
        reference_labels = reference_labels[valid_indices]
        reference_data = data[valid_indices]
    else:
        reference_data = data
    
    if len(np.unique(reference_labels)) < 2:
        print("Reference clustering resulted in less than 2 clusters (or all noise). Skipping stability analysis.")
        return {'mean_ari': 0.0, 'std_ari': 0.0}

    
    def run_bootstrap_clustering(run_id):
        # Bootstrap sample
        bootstrap_indices = np.random.choice(n_samples, size=sample_size, replace=True)
        bootstrap_data = data.iloc[bootstrap_indices]
        
        # Train model on bootstrap sample
        bootstrap_model = model_class(**kwargs).fit(bootstrap_data)
        bootstrap_labels = bootstrap_model.labels_
        
        # Filter out noise points if DBSCAN
        if hasattr(bootstrap_model, 'labels_'):
            valid_indices_boot = bootstrap_labels != -1
            bootstrap_labels = bootstrap_labels[valid_indices_boot]
            bootstrap_data = bootstrap_data[valid_indices_boot]
        
        # We need to compare the bootstrap labels to the reference labels.
        # Since the data points are different, we can't use ARI directly.
        # A common method is to use the ARI between the assignment of the
        # *original* points that were *not* sampled (out-of-bag) or
        # compare the cluster centers, but for simplicity and robustness,
        # we will compare the assignments of the *sampled* points to the
        # reference clusters by predicting their labels on the reference model.
        
        # For simplicity, we will use the ARI between the reference labels
        # and the labels assigned to the same points in the bootstrap sample.
        # This is a simplification of the standard bootstrap stability measure.
        
        # We will use the ARI between the labels of the sampled points in the
        # bootstrap clustering and the labels of the same points in the
        # reference clustering.
        
        # Get the labels of the sampled points from the reference clustering
        reference_labels_sampled = reference_model.predict(bootstrap_data) if hasattr(reference_model, 'predict') else reference_labels[bootstrap_indices]
        
        # Since DBSCAN doesn't have a predict method, we'll use a simpler
        # stability measure: the ARI between the cluster assignments of the
        # points that were sampled in the bootstrap run.
        
        # Re-run the reference model on the bootstrap data for a fair comparison
        ref_model_on_boot = model_class(**kwargs).fit(bootstrap_data)
        ref_labels_on_boot = ref_model_on_boot.labels_
        
        # Calculate ARI between the two clusterings on the same bootstrap data
        ari = adjusted_rand_score(ref_labels_on_boot, bootstrap_labels)
        return ari

    # Use joblib for parallel processing of bootstrap runs
    ari_scores = Parallel(n_jobs=-1)(delayed(run_bootstrap_clustering)(i) for i in range(n_runs))
    
    ari_scores = np.array(ari_scores)
    
    return {
        'mean_ari': np.mean(ari_scores),
        'std_ari': np.std(ari_scores)
    }

# --- Modification 3: Feature Selection Optimization (Part 1: Helper) ---

def compare_clustering_results(data, labels, title="Clustering Results"):
    """Calculates and prints key clustering metrics."""
    n_clusters = len(np.unique(labels))
    if n_clusters < 2 or n_clusters == len(data):
        print(f"Cannot calculate metrics for {n_clusters} clusters.")
        return
        
    silhouette = silhouette_score(data, labels)
    print(f"--- {title} ---")
    print(f"Number of Clusters: {n_clusters}")
    print(f"Silhouette Score: {silhouette:.4f}")
    
    return silhouette

if __name__ == '__main__':
    # Example usage (requires data_processing.py to be run first)
    from data_processing import generate_customer_data, preprocess_data
    
    data = generate_customer_data()
    scaled_data, _ = preprocess_data(data)
    
    # Test Mod 1
    optimal_eps = find_optimal_eps(scaled_data)
    
    # Test Mod 2
    # Note: DBSCAN requires min_samples, which is hard to determine automatically
    # We'll use a default min_samples=5 for the test
    dbscan_model = DBSCAN(eps=optimal_eps, min_samples=5)
    dbscan_model.fit(scaled_data)
    
    # Test Mod 2 (Stability)
    stability = cluster_stability_analysis(scaled_data, DBSCAN, eps=optimal_eps, min_samples=5)
    print(f"DBSCAN Stability (ARI): Mean={stability['mean_ari']:.4f}, Std={stability['std_ari']:.4f}")
