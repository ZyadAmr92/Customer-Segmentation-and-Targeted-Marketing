import pandas as pd
import numpy as np
from joblib import dump, load
from sklearn.cluster import MiniBatchKMeans, KMeans
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import silhouette_score
from src.data_processing import generate_customer_data, preprocess_data
from src.utils import compare_clustering_results

# --- Modification 3: Feature Selection Optimization ---

def feature_selection_optimization(data, labels=None):
    """
    Performs automated feature selection using three methods.
    
    Args:
        data (pd.DataFrame): The scaled data.
        labels (pd.Series or None): Cluster labels for supervised methods (like Mutual Info/RFE).
        
    Returns:
        pd.DataFrame: Data with selected features.
        list: List of selected feature names.
    """
    print("\n--- Feature Selection Optimization (Mod 3) ---")
    
    X = data.copy()
    
    # 1. Variance Threshold (Unsupervised)
    vt = VarianceThreshold(threshold=0.01) # Remove features with variance < 0.01
    X_vt = vt.fit_transform(X)
    vt_features = X.columns[vt.get_support()].tolist()
    print(f"1. Variance Threshold selected {len(vt_features)} features: {vt_features}")
    
    # 2. Mutual Information (Requires labels, treating clustering as classification for feature importance)
    if labels is not None and len(np.unique(labels)) > 1:
        # Use a subset of features from VT for MI
        X_mi = X[vt_features]
        mi_scores = mutual_info_classif(X_mi, labels, random_state=42)
        mi_series = pd.Series(mi_scores, index=vt_features).sort_values(ascending=False)
        # Select top 5 features based on MI
        mi_features = mi_series.head(5).index.tolist()
        print(f"2. Mutual Information selected top 5 features: {mi_features}")
        
        # 3. Recursive Feature Elimination (RFE) with Random Forest (Requires labels)
        # Use a simple classifier to rank features
        estimator = RandomForestClassifier(n_estimators=100, random_state=42)
        # RFE needs a target variable, so we use the initial cluster labels
        rfe = RFE(estimator, n_features_to_select=5, step=1)
        rfe.fit(X, labels)
        rfe_features = X.columns[rfe.support_].tolist()
        print(f"3. RFE selected top 5 features: {rfe_features}")
        
        # Combine selected features (using a union of the top performing sets)
        final_features = list(set(vt_features) | set(mi_features) | set(rfe_features))
        print(f"Final combined selected features: {final_features}")
        
        return X[final_features], final_features
    
    # Fallback if no labels are provided
    print("Skipping MI and RFE as no cluster labels were provided.")
    return X[vt_features], vt_features

# --- Modification 5: Memory Optimization (MiniBatchKMeans) ---

def train_optimized_kmeans(data, n_clusters=4, batch_size=1000):
    """
    Trains K-Means using MiniBatchKMeans for memory optimization (Mod 5).
    
    Args:
        data (pd.DataFrame): The scaled data.
        n_clusters (int): Number of clusters (K).
        batch_size (int): Size of the mini-batches.
        
    Returns:
        MiniBatchKMeans: The trained model.
    """
    print(f"\n--- Training MiniBatchKMeans (Mod 5) with K={n_clusters} ---")
    
    # We use the full data for training here, but MiniBatchKMeans is designed
    # for incremental learning on large datasets.
    model = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=42,
        batch_size=batch_size,
        n_init='auto'
    )
    model.fit(data)
    
    return model

def train_and_save_model(data, feature_names, model, filename='final_model.joblib'):
    """Trains the final model on selected features and saves it."""
    print(f"\n--- Final Model Training and Saving ---")
    
    # Select features
    X = data[feature_names]
    
    # Train the model
    model.fit(X)
    
    # Save the model
    dump(model, filename)
    print(f"Model saved to {filename}")
    
    # Evaluate and return labels
    labels = model.predict(X)
    compare_clustering_results(X, labels, title="Final Model Performance")
    
    return labels

if __name__ == '__main__':
    # 1. Generate and preprocess data
    raw_data = generate_customer_data()
    scaled_data, scaler = preprocess_data(raw_data)
    
    # Save the scaler (Prerequisite for Mod 4)
    dump(scaler, 'scaler.joblib')
    
    # 2. Initial Clustering (to get labels for supervised feature selection)
    initial_kmeans = KMeans(n_clusters=4, random_state=42, n_init='auto')
    initial_labels = initial_kmeans.fit_predict(scaled_data)
    
    # 3. Feature Selection (Mod 3)
    selected_data, selected_features = feature_selection_optimization(scaled_data, initial_labels)
    
    # 4. Train Optimized Model (Mod 5)
    final_model = train_optimized_kmeans(selected_data, n_clusters=4)
    
    # 5. Train and Save Final Model (Mod 4 Prerequisite)
    # Note: We save the MiniBatchKMeans model trained on the selected features
    final_labels = train_and_save_model(scaled_data, selected_features, final_model, filename='final_mbkmeans_model.joblib')
    
    # 6. Save the list of selected features for the API
    with open('selected_features.txt', 'w') as f:
        f.write('\n'.join(selected_features))
    print("Selected features saved to selected_features.txt")
    
    # 7. Test Mod 2 (Stability) - requires a trained model
    from src.utils import cluster_stability_analysis
    
    # Stability analysis on the selected features
    stability = cluster_stability_analysis(selected_data, MiniBatchKMeans, n_clusters=4, batch_size=1000)
    print(f"\nMiniBatchKMeans Stability (ARI) on selected features: Mean={stability['mean_ari']:.4f}, Std={stability['std_ari']:.4f}")
