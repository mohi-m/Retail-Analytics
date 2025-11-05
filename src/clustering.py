"""
Clustering Module
=================
Functions for customer segmentation using K-means clustering.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def prepare_clustering_data(df, features):
    """
    Prepare data for clustering by selecting and scaling features.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    features : list
        List of feature names to use for clustering

    Returns:
    --------
    pd.DataFrame, StandardScaler
        Scaled features and fitted scaler
    """
    # Select features
    X = df[features].copy()

    # Handle missing values
    X = X.fillna(X.median())

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=features, index=df.index)

    logger.info(f"Prepared {len(features)} features for clustering")
    return X_scaled_df, scaler


def elbow_method(X, max_clusters=10):
    """
    Perform elbow method to determine optimal number of clusters.

    Parameters:
    -----------
    X : array-like
        Feature matrix
    max_clusters : int
        Maximum number of clusters to test

    Returns:
    --------
    dict
        Dictionary with inertias and cluster range
    """
    inertias = []
    cluster_range = range(2, max_clusters + 1)

    for k in cluster_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)

    logger.info(f"Elbow method completed for {max_clusters} clusters")

    return {"cluster_range": list(cluster_range), "inertias": inertias}


def silhouette_analysis(X, max_clusters=10):
    """
    Perform silhouette analysis to evaluate clustering quality.

    Parameters:
    -----------
    X : array-like
        Feature matrix
    max_clusters : int
        Maximum number of clusters to test

    Returns:
    --------
    dict
        Dictionary with silhouette scores and cluster range
    """
    silhouette_scores = []
    cluster_range = range(2, max_clusters + 1)

    for k in cluster_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        score = silhouette_score(X, labels)
        silhouette_scores.append(score)

    logger.info(f"Silhouette analysis completed for {max_clusters} clusters")

    return {
        "cluster_range": list(cluster_range),
        "silhouette_scores": silhouette_scores,
    }


def plot_cluster_evaluation(elbow_results, silhouette_results, save_path=None):
    """
    Plot elbow method and silhouette scores.

    Parameters:
    -----------
    elbow_results : dict
        Results from elbow_method
    silhouette_results : dict
        Results from silhouette_analysis
    save_path : str, optional
        Path to save the figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Elbow plot
    axes[0].plot(
        elbow_results["cluster_range"],
        elbow_results["inertias"],
        "bo-",
        linewidth=2,
        markersize=8,
    )
    axes[0].set_xlabel("Number of Clusters", fontsize=12)
    axes[0].set_ylabel("Inertia (Within-Cluster Sum of Squares)", fontsize=12)
    axes[0].set_title("Elbow Method for Optimal K", fontsize=14, fontweight="bold")
    axes[0].grid(True, alpha=0.3)

    # Silhouette plot
    axes[1].plot(
        silhouette_results["cluster_range"],
        silhouette_results["silhouette_scores"],
        "go-",
        linewidth=2,
        markersize=8,
    )
    axes[1].set_xlabel("Number of Clusters", fontsize=12)
    axes[1].set_ylabel("Silhouette Score", fontsize=12)
    axes[1].set_title(
        "Silhouette Score by Number of Clusters", fontsize=14, fontweight="bold"
    )
    axes[1].grid(True, alpha=0.3)

    # Mark optimal point (highest silhouette score)
    optimal_k = silhouette_results["cluster_range"][
        np.argmax(silhouette_results["silhouette_scores"])
    ]
    axes[1].axvline(
        optimal_k, color="red", linestyle="--", label=f"Optimal K = {optimal_k}"
    )
    axes[1].legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Cluster evaluation plot saved to {save_path}")

    plt.show()

    return optimal_k


def perform_kmeans_clustering(X, n_clusters, random_state=42):
    """
    Perform K-means clustering.

    Parameters:
    -----------
    X : array-like
        Feature matrix
    n_clusters : int
        Number of clusters
    random_state : int
        Random state for reproducibility

    Returns:
    --------
    KMeans, array
        Fitted model and cluster labels
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(X)

    # Calculate clustering metrics
    silhouette = silhouette_score(X, labels)
    davies_bouldin = davies_bouldin_score(X, labels)
    calinski_harabasz = calinski_harabasz_score(X, labels)

    logger.info(f"K-means clustering completed with {n_clusters} clusters")
    logger.info(f"  Silhouette Score: {silhouette:.4f}")
    logger.info(f"  Davies-Bouldin Index: {davies_bouldin:.4f} (lower is better)")
    logger.info(
        f"  Calinski-Harabasz Index: {calinski_harabasz:.4f} (higher is better)"
    )

    return kmeans, labels


def profile_clusters(df, labels, features):
    """
    Profile clusters by computing statistics for each cluster.

    Parameters:
    -----------
    df : pd.DataFrame
        Original dataframe with features
    labels : array
        Cluster labels
    features : list
        List of features used for clustering

    Returns:
    --------
    pd.DataFrame
        Cluster profiles with statistics
    """
    df_profiling = df.copy()
    df_profiling["Cluster"] = labels

    # Calculate statistics for each cluster
    profile = df_profiling.groupby("Cluster")[features].agg(
        ["mean", "median", "std", "min", "max"]
    )

    # Add cluster sizes
    cluster_sizes = df_profiling["Cluster"].value_counts().sort_index()

    logger.info(f"Cluster profiles created")
    logger.info(f"Cluster sizes: {cluster_sizes.to_dict()}")

    return profile, cluster_sizes


def assign_cluster_names(
    df, labels, rfm_features=["Recency_Days", "Frequency", "Monetary"]
):
    """
    Assign meaningful names to clusters based on RFM profiles.

    Parameters:
    -----------
    df : pd.DataFrame
        Dataframe with features
    labels : array
        Cluster labels
    rfm_features : list
        RFM feature names

    Returns:
    --------
    dict
        Mapping of cluster numbers to names
    """
    df_temp = df.copy()
    df_temp["Cluster"] = labels

    # Calculate mean RFM for each cluster
    cluster_means = df_temp.groupby("Cluster")[rfm_features].mean()

    cluster_names = {}

    for cluster_id in cluster_means.index:
        r = cluster_means.loc[cluster_id, rfm_features[0]]  # Recency
        f = cluster_means.loc[cluster_id, rfm_features[1]]  # Frequency
        m = cluster_means.loc[cluster_id, rfm_features[2]]  # Monetary

        # Normalize to compare
        r_pct = (r - cluster_means[rfm_features[0]].min()) / (
            cluster_means[rfm_features[0]].max() - cluster_means[rfm_features[0]].min()
        )
        f_pct = (f - cluster_means[rfm_features[1]].min()) / (
            cluster_means[rfm_features[1]].max() - cluster_means[rfm_features[1]].min()
        )
        m_pct = (m - cluster_means[rfm_features[2]].min()) / (
            cluster_means[rfm_features[2]].max() - cluster_means[rfm_features[2]].min()
        )

        # Assign names based on characteristics
        if f_pct > 0.7 and m_pct > 0.7 and r_pct < 0.3:
            name = "Champions"
        elif f_pct > 0.5 and m_pct > 0.5:
            name = "Loyal Customers"
        elif r_pct < 0.3 and f_pct < 0.5:
            name = "New Customers"
        elif r_pct > 0.6 and f_pct > 0.5:
            name = "At Risk"
        elif r_pct > 0.7:
            name = "Lost Customers"
        else:
            name = f"Segment {cluster_id}"

        cluster_names[cluster_id] = name

    logger.info(f"Cluster names assigned: {cluster_names}")
    return cluster_names


def visualize_clusters_pca(X, labels, save_path=None):
    """
    Visualize clusters using PCA for dimensionality reduction.

    Parameters:
    -----------
    X : array-like
        Feature matrix
    labels : array
        Cluster labels
    save_path : str, optional
        Path to save the figure
    """
    # Apply PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    # Plot
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=labels,
        cmap="viridis",
        alpha=0.6,
        s=50,
        edgecolors="k",
        linewidth=0.5,
    )
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)", fontsize=12)
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)", fontsize=12)
    plt.title("Customer Segments Visualization (PCA)", fontsize=14, fontweight="bold")
    plt.colorbar(scatter, label="Cluster")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"PCA visualization saved to {save_path}")

    plt.show()

    logger.info(
        f"Total variance explained by 2 PCs: {pca.explained_variance_ratio_.sum():.2%}"
    )


def visualize_clusters_tsne(X, labels, save_path=None):
    """
    Visualize clusters using t-SNE for dimensionality reduction.

    Parameters:
    -----------
    X : array-like
        Feature matrix
    labels : array
        Cluster labels
    save_path : str, optional
        Path to save the figure
    """
    # Apply t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_tsne = tsne.fit_transform(X)

    # Plot
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(
        X_tsne[:, 0],
        X_tsne[:, 1],
        c=labels,
        cmap="viridis",
        alpha=0.6,
        s=50,
        edgecolors="k",
        linewidth=0.5,
    )
    plt.xlabel("t-SNE Component 1", fontsize=12)
    plt.ylabel("t-SNE Component 2", fontsize=12)
    plt.title("Customer Segments Visualization (t-SNE)", fontsize=14, fontweight="bold")
    plt.colorbar(scatter, label="Cluster")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"t-SNE visualization saved to {save_path}")

    plt.show()


def plot_cluster_distribution(df, labels, categorical_features, save_path=None):
    """
    Plot distribution of categorical features across clusters.

    Parameters:
    -----------
    df : pd.DataFrame
        Dataframe with features
    labels : array
        Cluster labels
    categorical_features : list
        List of categorical feature names
    save_path : str, optional
        Path to save the figure
    """
    df_plot = df.copy()
    df_plot["Cluster"] = labels

    n_features = len(categorical_features)
    fig, axes = plt.subplots(
        (n_features + 1) // 2, 2, figsize=(15, 5 * ((n_features + 1) // 2))
    )
    axes = axes.flatten()

    for idx, feature in enumerate(categorical_features):
        cross_tab = (
            pd.crosstab(df_plot["Cluster"], df_plot[feature], normalize="index") * 100
        )
        cross_tab.plot(kind="bar", ax=axes[idx], stacked=True)
        axes[idx].set_title(
            f"{feature} Distribution by Cluster", fontsize=12, fontweight="bold"
        )
        axes[idx].set_xlabel("Cluster")
        axes[idx].set_ylabel("Percentage (%)")
        axes[idx].legend(title=feature, bbox_to_anchor=(1.05, 1), loc="upper left")
        axes[idx].grid(True, alpha=0.3, axis="y")

    # Remove extra subplots
    for idx in range(n_features, len(axes)):
        fig.delaxes(axes[idx])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Cluster distribution plot saved to {save_path}")

    plt.show()


if __name__ == "__main__":
    print("Clustering Module Loaded")
    print("Available functions:")
    print("  - prepare_clustering_data()")
    print("  - elbow_method()")
    print("  - silhouette_analysis()")
    print("  - perform_kmeans_clustering()")
    print("  - profile_clusters()")
    print("  - visualize_clusters_pca()")
    print("  - visualize_clusters_tsne()")
