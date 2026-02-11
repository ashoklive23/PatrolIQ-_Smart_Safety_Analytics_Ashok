"""
PatrolIQ - Machine Learning Pipeline
=====================================
Clustering (K-Means, DBSCAN, Hierarchical) and Dimensionality Reduction
(PCA, t-SNE) with MLflow experiment tracking.
"""

import pandas as pd
import numpy as np
import os
import time
import pickle
import warnings
import mlflow
import mlflow.sklearn

from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from scipy.cluster.hierarchy import dendrogram, linkage

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MLFLOW_DIR = os.path.join(BASE_DIR, "mlruns")

for d in [MODELS_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)


def load_processed_data() -> pd.DataFrame:
    """Load the preprocessed dataset."""
    path = os.path.join(DATA_DIR, "chicago_crimes_processed.csv")
    df = pd.read_csv(path, parse_dates=["Date"])
    return df


def prepare_geo_features(df: pd.DataFrame, sample_size: int = 50000):
    """Prepare geographic features for clustering."""
    geo_df = df[["Latitude", "Longitude"]].dropna()
    if len(geo_df) > sample_size:
        geo_df = geo_df.sample(n=sample_size, random_state=42)
    scaler = StandardScaler()
    geo_scaled = scaler.fit_transform(geo_df)
    return geo_df, geo_scaled, scaler


def prepare_temporal_features(df: pd.DataFrame, sample_size: int = 50000):
    """Prepare temporal features for clustering."""
    temporal_cols = ["Hour", "Day_of_Week_Num", "Month", "Crime_Severity_Score"]
    temp_df = df[temporal_cols].dropna()
    if len(temp_df) > sample_size:
        temp_df = temp_df.sample(n=sample_size, random_state=42)
    scaler = StandardScaler()
    temp_scaled = scaler.fit_transform(temp_df)
    return temp_df, temp_scaled, scaler


def prepare_full_features(df: pd.DataFrame, sample_size: int = 50000):
    """Prepare full feature set for dimensionality reduction."""
    feature_cols = [
        "Latitude", "Longitude", "Hour", "Day_of_Week_Num", "Month",
        "Crime_Severity_Score", "Beat", "District", "Ward",
        "Community Area", "Is_Weekend",
    ]
    feat_df = df[feature_cols].dropna()
    # Convert boolean
    feat_df["Is_Weekend"] = feat_df["Is_Weekend"].astype(int)

    if len(feat_df) > sample_size:
        feat_df = feat_df.sample(n=sample_size, random_state=42)

    scaler = StandardScaler()
    feat_scaled = scaler.fit_transform(feat_df)
    return feat_df, feat_scaled, scaler, feature_cols


# ═══════════════════════════════════════════════════════════════════════════════
# CLUSTERING
# ═══════════════════════════════════════════════════════════════════════════════

def run_kmeans_geo(geo_scaled, n_clusters=7):
    """K-Means geographic clustering."""
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
    labels = model.fit_predict(geo_scaled)
    return model, labels


def run_dbscan_geo(geo_scaled, eps=0.3, min_samples=50):
    """DBSCAN geographic clustering."""
    model = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    labels = model.fit_predict(geo_scaled)
    return model, labels


def run_hierarchical_geo(geo_scaled, n_clusters=7):
    """Hierarchical geographic clustering."""
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    labels = model.fit_predict(geo_scaled)
    return model, labels


def run_kmeans_temporal(temp_scaled, n_clusters=5):
    """K-Means temporal clustering."""
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(temp_scaled)
    return model, labels


def compute_cluster_metrics(X, labels, algorithm_name=""):
    """Compute clustering evaluation metrics."""
    unique_labels = set(labels)
    unique_labels.discard(-1)

    if len(unique_labels) < 2:
        return {"algorithm": algorithm_name, "n_clusters": len(unique_labels),
                "silhouette_score": -1, "davies_bouldin_index": -1,
                "calinski_harabasz_score": -1}

    # Filter out noise for metrics
    mask = labels != -1
    if mask.sum() < 2:
        return {"algorithm": algorithm_name, "n_clusters": len(unique_labels),
                "silhouette_score": -1, "davies_bouldin_index": -1,
                "calinski_harabasz_score": -1}

    sil = silhouette_score(X[mask], labels[mask], sample_size=min(10000, mask.sum()))
    db = davies_bouldin_score(X[mask], labels[mask])
    ch = calinski_harabasz_score(X[mask], labels[mask])

    return {
        "algorithm": algorithm_name,
        "n_clusters": len(unique_labels),
        "silhouette_score": round(sil, 4),
        "davies_bouldin_index": round(db, 4),
        "calinski_harabasz_score": round(ch, 2),
    }


def find_optimal_k(X, k_range=range(3, 12)):
    """Elbow method to find optimal K for K-Means."""
    inertias = []
    silhouettes = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        sil = silhouette_score(X, labels, sample_size=min(10000, len(X)))
        silhouettes.append(sil)
    return list(k_range), inertias, silhouettes


# ═══════════════════════════════════════════════════════════════════════════════
# DIMENSIONALITY REDUCTION
# ═══════════════════════════════════════════════════════════════════════════════

def run_pca(feat_scaled, n_components=5):
    """PCA dimensionality reduction (Ensuring >70% variance)."""
    pca = PCA(n_components=n_components, random_state=42)
    components = pca.fit_transform(feat_scaled)
    return pca, components


def run_tsne(feat_scaled, n_components=2, perplexity=30, sample_size=10000):
    """t-SNE dimensionality reduction (uses sample for speed)."""
    if len(feat_scaled) > sample_size:
        idx = np.random.RandomState(42).choice(len(feat_scaled), sample_size, replace=False)
        data = feat_scaled[idx]
    else:
        idx = np.arange(len(feat_scaled))
        data = feat_scaled

    tsne = TSNE(n_components=n_components, perplexity=perplexity,
                random_state=42, max_iter=1000, learning_rate="auto", init="pca")
    components = tsne.fit_transform(data)
    return tsne, components, idx


# ═══════════════════════════════════════════════════════════════════════════════
# MLFLOW INTEGRATION
# ═══════════════════════════════════════════════════════════════════════════════

def setup_mlflow():
    """Configure MLflow tracking."""
    mlflow.set_tracking_uri(f"file:///{MLFLOW_DIR.replace(os.sep, '/')}")
    mlflow.set_experiment("PatrolIQ_Crime_Analytics")


def log_clustering_experiment(algorithm_name, params, metrics, model=None):
    """Log a clustering experiment to MLflow."""
    setup_mlflow()
    with mlflow.start_run(run_name=f"{algorithm_name}_clustering"):
        mlflow.set_tag("model_type", "clustering")
        mlflow.set_tag("algorithm", algorithm_name)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if model is not None and hasattr(model, "predict"):
            mlflow.sklearn.log_model(model, artifact_path=algorithm_name)


def log_dimred_experiment(technique_name, params, metrics, model=None):
    """Log a dimensionality reduction experiment to MLflow."""
    setup_mlflow()
    with mlflow.start_run(run_name=f"{technique_name}_dimred"):
        mlflow.set_tag("model_type", "dimensionality_reduction")
        mlflow.set_tag("technique", technique_name)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if model is not None:
            mlflow.sklearn.log_model(model, artifact_path=technique_name)


# ═══════════════════════════════════════════════════════════════════════════════
# FULL PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def run_full_pipeline():
    """Execute the complete ML pipeline with MLflow tracking."""
    print("=" * 60)
    print("PatrolIQ - ML Pipeline")
    print("=" * 60)

    setup_mlflow()
    df = load_processed_data()
    print(f"Loaded {len(df):,} records")

    # ── 1. Geographic Clustering ──────────────────────────────────────
    print("\n[1/6] Geographic Clustering...")
    geo_df, geo_scaled, geo_scaler = prepare_geo_features(df)

    # Elbow method
    print("  Finding optimal K...")
    k_range, inertias, sil_scores = find_optimal_k(geo_scaled)
    elbow_results = pd.DataFrame({
        "k": k_range, "inertia": inertias, "silhouette": sil_scores
    })
    elbow_results.to_csv(os.path.join(RESULTS_DIR, "elbow_results.csv"), index=False)

    best_k = k_range[np.argmax(sil_scores)]
    print(f"  Best K={best_k} (silhouette={max(sil_scores):.4f})")

    # K-Means
    print(f"  Running K-Means (k={best_k})...")
    km_model, km_labels = run_kmeans_geo(geo_scaled, n_clusters=best_k)
    km_metrics = compute_cluster_metrics(geo_scaled, km_labels, "KMeans")
    log_clustering_experiment("KMeans_Geographic", {"n_clusters": best_k, "feature": "geographic"},
                              {k: v for k, v in km_metrics.items() if isinstance(v, (int, float))},
                              km_model)
    print(f"  K-Means: {km_metrics}")

    # DBSCAN
    print("  Running DBSCAN...")
    db_model, db_labels = run_dbscan_geo(geo_scaled, eps=0.3, min_samples=50)
    db_metrics = compute_cluster_metrics(geo_scaled, db_labels, "DBSCAN")
    log_clustering_experiment("DBSCAN_Geographic", {"eps": 0.3, "min_samples": 50, "feature": "geographic"},
                              {k: v for k, v in db_metrics.items() if isinstance(v, (int, float))},
                              db_model)
    print(f"  DBSCAN: {db_metrics}")

    # Hierarchical
    print(f"  Running Hierarchical (k={best_k})...")
    hc_model, hc_labels = run_hierarchical_geo(geo_scaled, n_clusters=best_k)
    hc_metrics = compute_cluster_metrics(geo_scaled, hc_labels, "Hierarchical")
    log_clustering_experiment("Hierarchical_Geographic",
                              {"n_clusters": best_k, "linkage": "ward", "feature": "geographic"},
                              {k: v for k, v in hc_metrics.items() if isinstance(v, (int, float))})
    print(f"  Hierarchical: {hc_metrics}")

    # ── 2. Temporal Clustering ────────────────────────────────────────
    print("\n[2/6] Temporal Clustering...")
    temp_df, temp_scaled, temp_scaler = prepare_temporal_features(df)

    km_temp_model, km_temp_labels = run_kmeans_temporal(temp_scaled, n_clusters=5)
    temp_metrics = compute_cluster_metrics(temp_scaled, km_temp_labels, "KMeans_Temporal")
    log_clustering_experiment("KMeans_Temporal",
                              {"n_clusters": 5, "feature": "temporal"},
                              {k: v for k, v in temp_metrics.items() if isinstance(v, (int, float))},
                              km_temp_model)
    print(f"  Temporal K-Means: {temp_metrics}")

    # ── 3. PCA ────────────────────────────────────────────────────────
    print("\n[3/6] PCA Dimensionality Reduction...")
    feat_df, feat_scaled, feat_scaler, feature_cols = prepare_full_features(df)

    pca_model, pca_components = run_pca(feat_scaled, n_components=5)
    explained_var = pca_model.explained_variance_ratio_
    cumulative_var = np.cumsum(explained_var)
    print(f"  PCA Explained Variance: {explained_var}")
    print(f"  PCA Cumulative Variance: {cumulative_var}")

    log_dimred_experiment("PCA", {"n_components": 5},
                          {"explained_variance_pc1": explained_var[0],
                           "cumulative_variance": cumulative_var[-1]},
                          pca_model)

    # ── 4. t-SNE ──────────────────────────────────────────────────────
    print("\n[4/6] t-SNE Dimensionality Reduction...")
    tsne_model, tsne_components, tsne_idx = run_tsne(feat_scaled, perplexity=30)
    log_dimred_experiment("tSNE", {"perplexity": 30, "n_iter": 1000},
                          {"kl_divergence": float(tsne_model.kl_divergence_)})
    print(f"  t-SNE KL Divergence: {tsne_model.kl_divergence_:.4f}")

    # ── 5. Save All Results ───────────────────────────────────────────
    print("\n[5/6] Saving results...")

    # Save geo clustering labels
    geo_results = geo_df.copy()
    geo_results["KMeans_Cluster"] = km_labels
    geo_results["DBSCAN_Cluster"] = db_labels
    geo_results["Hierarchical_Cluster"] = hc_labels
    geo_results.to_csv(os.path.join(RESULTS_DIR, "geo_clustering_results.csv"), index=False)

    # Save temporal clustering labels
    temp_results = temp_df.copy()
    temp_results["Temporal_Cluster"] = km_temp_labels
    temp_results.to_csv(os.path.join(RESULTS_DIR, "temporal_clustering_results.csv"), index=False)

    # Save PCA results
    pca_df = pd.DataFrame(pca_components, columns=[f"PC{i+1}" for i in range(pca_components.shape[1])])
    pca_df.to_csv(os.path.join(RESULTS_DIR, "pca_results.csv"), index=False)

    # Save PCA feature importance
    pca_importance = pd.DataFrame(
        pca_model.components_.T,
        columns=[f"PC{i+1}" for i in range(pca_model.n_components_)],
        index=feature_cols,
    )
    pca_importance.to_csv(os.path.join(RESULTS_DIR, "pca_feature_importance.csv"))

    # Save PCA explained variance
    pca_var_df = pd.DataFrame({
        "Component": [f"PC{i+1}" for i in range(len(explained_var))],
        "Explained_Variance_Ratio": explained_var,
        "Cumulative_Variance": cumulative_var,
    })
    pca_var_df.to_csv(os.path.join(RESULTS_DIR, "pca_variance.csv"), index=False)

    # Save t-SNE results
    tsne_df = pd.DataFrame(tsne_components, columns=["tSNE1", "tSNE2"])
    tsne_df.to_csv(os.path.join(RESULTS_DIR, "tsne_results.csv"), index=False)

    # Save clustering metrics comparison
    all_metrics = pd.DataFrame([km_metrics, db_metrics, hc_metrics, temp_metrics])
    all_metrics.to_csv(os.path.join(RESULTS_DIR, "clustering_metrics.csv"), index=False)

    # ── 6. Save Models ───────────────────────────────────────────────
    print("\n[6/6] Saving models...")

    artifacts = {
        "kmeans_geo": km_model,
        "dbscan_geo": db_model,
        "hierarchical_geo": hc_model,
        "kmeans_temporal": km_temp_model,
        "pca": pca_model,
        "geo_scaler": geo_scaler,
        "temporal_scaler": temp_scaler,
        "feature_scaler": feat_scaler,
    }
    for name, obj in artifacts.items():
        path = os.path.join(MODELS_DIR, f"{name}.pkl")
        with open(path, "wb") as f:
            pickle.dump(obj, f)
        print(f"  Saved: {path}")

    # Save metadata
    metadata = {
        "best_k_geo": best_k,
        "feature_cols": feature_cols,
        "geo_sample_size": len(geo_df),
        "temporal_sample_size": len(temp_df),
        "full_feature_sample_size": len(feat_df),
        "tsne_sample_indices": tsne_idx.tolist(),
    }
    with open(os.path.join(MODELS_DIR, "metadata.pkl"), "wb") as f:
        pickle.dump(metadata, f)

    print("\n" + "=" * 60)
    print("ML Pipeline complete!")
    print("=" * 60)

    return {
        "geo_results": geo_results,
        "temp_results": temp_results,
        "pca_df": pca_df,
        "tsne_df": tsne_df,
        "all_metrics": all_metrics,
        "pca_importance": pca_importance,
        "pca_variance": pca_var_df,
        "elbow_results": elbow_results,
    }


if __name__ == "__main__":
    run_full_pipeline()
